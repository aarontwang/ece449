"""PIR-triggered camera that runs the deterrent (servo + sound + light) when a stuffed animal is in the photo.

Flow: PIR motion -> (at night: light on) -> capture + YOLO repeatedly for timing['detect_window'] s -> if any plush box (stuffed animal /
plush toy / teddy bear) has confidence >= ANIMAL_THRESHOLD: servo, sound and light all at once ->
cooldown, wait for the PIR to go low -> wait for motion again. Person boxes are drawn but ignored.

Copy of pir_camera.py using one NCNN model: the YOLO26s fine-tune on the 2-class dataset
(yolo26s_ncnn_model/, classes 0 'stuffed animal' / 1 'person', trained by slurm/train_yolo26s.sbatch and
exported with `python export.py --weights runs/detect/yolo26s_<jobid>/weights/best.pt`).
Run `python pir_camera_animal_light.py --model world` to use the YOLOv8-World export instead.
decide() treats every class except `person` as a plush, so either NCNN export drops in via MODEL.

GUI (default; `--no-gui` for the old headless loop): a window on the Pi desktop with the live camera
feed, the last detection (annotated), a status for PIR / speaker / light / servo, and buttons to
fire each one by hand, simulate a PIR trigger (capture + detect), or run the full deterrent as if a
plush had been detected.
"""
from gpiozero import Device, MotionSensor, LED, DigitalOutputDevice
# from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep, monotonic
import argparse
import collections
import os
import signal
import threading
from datetime import datetime
from datetime import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from picamera2 import Picamera2
from ultralytics import YOLO

from sound import play_sound, play_sounds_for
from servo_script import run_servo


# Device.pin_factory = LGPIOFactory()
pir = MotionSensor(12)
# led = LED(16)
# led.off()

home_dir = os.environ['HOME']
repo = f"{home_dir}/ece449"

sd_dir = "/media/kachow/0403-0201/images"

pi_save_dir = f"{repo}/images"
os.makedirs(pi_save_dir, exist_ok=True)

# --model picks the NCNN export. Both have a 'person' class and only plush classes otherwise, so decide() is the same.
MODELS = {
    "yolo26s": f"{repo}/yolo26s_ncnn_model",            # YOLO26s fine-tune on data_binary (default)
    "world": f"{repo}/yolov8s-worldv2_ncnn_model",      # zero-shot YOLOv8-World, prompts baked in by export.py
}
ap = argparse.ArgumentParser(description="PIR-triggered plush detector")
ap.add_argument("--model", default="world", metavar="NAME|PATH",
                help=f"one of {', '.join(MODELS)} or a path to an NCNN model folder / .pt (default: world)")
ap.add_argument("--no-gui", action="store_true", help="run headless (no window)")
args = ap.parse_args()
MODEL = MODELS.get(args.model, args.model)
ANIMAL_THRESHOLD = 0.3   # min plush-box confidence to trigger the deterrent (start value; GUI slider changes it)
thresh = {"plush": ANIMAL_THRESHOLD}
# GUI-adjustable. Servo pulse width in microseconds: nominally 1500 = stop, 2000 = full forward, 1000 = full
# back. center_us is the pulse that stops this servo (measured: 1500), used for the pauses.
servo_cfg = {"fwd_us": 2000, "fwd_seconds": 5.0, "back_us": 1000, "back_seconds": 5.0, "center_us": 1500}


def us_to_value(us):
    """Pulse width in us -> run_servo's value scale (-1..1 = 1000..2000 us)."""
    return max(-1.0, min(1.0, (us - 1500) / 500))
light_cfg = {"hz": 1.0}           # blink rate of the light during the deterrent
IMGSZ = 640
# The plush threshold is also YOLO's conf floor. A very low floor (e.g. 0.01) makes the
# model emit thousands of candidates and NMS on the Pi CPU exceeds its 2 s limit ('NMS time limit
# exceeded'), after which the result may be incomplete.
MIN_THRESHOLD = 0.10     # slider floor: lower makes NMS too slow on the Pi CPU (see above)
MAX_DET = 20
# GUI-adjustable timing (seconds)
timing = {
    "detect_window": 2.0,   # after a trigger, keep capturing + running YOLO this long (stops early on a plush)
    "cooldown": 5.0,        # after each trigger, wait this long before the PIR is re-armed
    "deter": 5.0,           # scare length: sound (repeated / cut off) and light blink last exactly this long
}

# Relay control
TRIGGER_PIN = 4
outputlight = DigitalOutputDevice(
    TRIGGER_PIN,
    active_high = True,
    initial_value = False
)

# configure camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (2304, 1296)}))
picam2.start()

model = YOLO(MODEL)
PERSON = next((i for i, n in model.names.items() if n == "person"), None)
print(f"classes: {model.names}  trigger on any non-person class >= {thresh['plush']}")

# warm-up: the first NCNN inference is slow, so do it now rather than on the first real trigger.
# A black frame, not a camera frame, so it can never detect anything; the result is discarded.
frame = np.zeros((1296, 2304, 3), np.uint8)
model(frame, imgsz=IMGSZ, conf=ANIMAL_THRESHOLD, max_det=MAX_DET, verbose=False)


# ---- shared state (read by the GUI) ---------------------------------------------------------------

log_lines = collections.deque(maxlen=8)


def log(msg):
    line = f"{datetime.now():%H:%M:%S}  {msg}"
    print(line, flush=True)
    log_lines.append(line)


busy = {"sound": False, "servo": False, "light": False, "deter": False, "detect": False}
phase = {"now": "starting"}     # detection-loop phase shown under PIR: idle/triggered/capturing/running YOLO/scaring/cooldown


def set_phase(name):
    phase["now"] = name
    log(f"[{name}]")
last = {"image": None, "verdict": "no detection yet"}   # annotated BGR frame + text of the last detection


# ---- camera: one thread owns capture_array(); everyone else reads the latest frame -----------------

frame_cond = threading.Condition()
latest = {"frame": frame, "n": 0}


def camera_loop():
    while True:
        f = picam2.capture_array()
        with frame_cond:
            latest["frame"] = f
            latest["n"] += 1
            frame_cond.notify_all()


def fresh_frame():
    """A frame captured after this call (so it sees the light if it was just switched on)."""
    with frame_cond:
        n = latest["n"]
        frame_cond.wait_for(lambda: latest["n"] >= n + 2, timeout=2)
        return latest["frame"]


def decide(result) -> tuple[str, float]:
    """Return (label, best plush conf) for one prediction result. Person boxes are ignored."""
    plush = max((p for c, p in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()) if int(c) != PERSON),
                default=0.0)
    return ("stuffed_animal" if plush >= thresh["plush"] else "nothing"), plush


# ---- outputs ---------------------------------------------------------------------------------------

# light controlling function
def blink(stop):
    """Toggle the light at light_cfg["hz"] (read live, so the slider applies mid-blink) until `stop` is set."""
    busy["light"] = True
    try:
        while not stop.is_set():
            outputlight.toggle()
            stop.wait(0.5 / light_cfg["hz"])
    finally:
        outputlight.off()
        busy["light"] = False


def light_on(seconds=5):
    """Blink the light for `seconds` (the GUI's Flash button)."""
    stop = threading.Event()
    threading.Timer(seconds, stop.set).start()
    blink(stop)


def sound():
    busy["sound"] = True
    try:
        play_sound()
    except Exception as e:
        log(f"sound failed: {e}")
    finally:
        busy["sound"] = False


def servo(stop=None):
    busy["servo"] = True
    try:
        c = servo_cfg
        # run_servo spins at +speed then -back_speed, so pass the back pulse negated
        run_servo(stop, seconds=c["fwd_seconds"], speed=us_to_value(c["fwd_us"]),
                  back_seconds=c["back_seconds"], back_speed=-us_to_value(c["back_us"]),
                  neutral=us_to_value(c["center_us"]))
    except Exception as e:
        log(f"servo failed: {e}")
    finally:
        busy["servo"] = False


def deter():
    """What happens when a plush is detected."""
    if busy["deter"]:
        return
    busy["deter"] = True
    try:
        length = timing["deter"]
        log(f"Kachow: servo + sound + light ({length:g}s)")
        # all three at once: servo (its own timing) and blinking light in background threads, while the
        # sound repeats / is cut off to last exactly `length` seconds; the light stops at the same time
        stop_servo = threading.Event()
        servo_thread = threading.Thread(target=servo, args=(stop_servo,), daemon=True)
        if not busy["servo"]:
            servo_thread.start()
        stop_light = threading.Event()
        light_thread = threading.Thread(target=blink, args=(stop_light,), daemon=True)
        if not busy["light"]:
            light_thread.start()
        busy["sound"] = True
        try:
            play_sounds_for(length)
        except Exception as e:
            log(f"sound failed: {e}")
        finally:
            busy["sound"] = False
            stop_light.set()
        stop_servo.set()
        if light_thread.is_alive():
            light_thread.join()
        if servo_thread.is_alive():
            servo_thread.join()
    finally:
        busy["deter"] = False


# ---- detection ---------------------------------------------------------------------------------------

motion = threading.Event()          # set by the PIR or by the GUI's "simulate motion" button
pir.when_motion = motion.set


def stamp(img, text):
    """Draw `text` in the top-right corner of a BGR image (white on a black box), in place."""
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, img.shape[1] / 1600, max(1, img.shape[1] // 800)
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    pad = int(10 * scale)
    x, y = img.shape[1] - w - 2 * pad, 2 * pad + h
    cv2.rectangle(img, (x - pad, y - h - pad), (x + w + pad, y + base + pad), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return img


def detect_once():
    """Run YOLO on fresh frames for timing["detect_window"] s after a trigger; stop early on the first plush.
    Returns "stuffed_animal" or "nothing". Saves/shows the hit frame, or the best miss."""
    busy["detect"] = True
    night = False
    try:
        # if between 5pm and 7:30am and motion is detected, keep the light on for the whole window
        ny_now = datetime.now(ZoneInfo("America/New_York"))
        sunset = time(17, 0, 0)
        sunrise = time(7, 30, 0)
        night = ny_now.time() >= sunset or ny_now.time() <= sunrise
        if night:
            outputlight.on()
            sleep(0.5)

        best = None                      # (plush, label, result) with the highest plush conf so far
        n = 0
        end = monotonic() + timing["detect_window"]
        while True:
            n += 1
            set_phase(f"capturing #{n}" + (" (light on)" if night else ""))
            frame = fresh_frame()

            set_phase(f"running YOLO #{n}")
            t0 = monotonic()
            result = model(frame, imgsz=IMGSZ, conf=thresh["plush"], max_det=MAX_DET, verbose=False)[0]
            ms = (monotonic() - t0) * 1000
            label, plush = decide(result)
            log(f"YOLO #{n}: {ms:.0f} ms -> {label} (plush {plush:.2f})")
            if best is None or plush > best[0]:
                best = (plush, label, result)
            if label == "stuffed_animal" or monotonic() >= end:
                break
    finally:
        if night:
            outputlight.off()
        busy["detect"] = False

    plush, label, result = best
    dt = datetime.now()
    img = result.plot()
    last["image"] = img                   # GUI shows it without the timestamp
    last["verdict"] = f"{datetime.now():%H:%M:%S}  {label}  (plush {plush:.2f}, {n} frame{'s' if n > 1 else ''})"

    # save only plush detections: annotated + timestamped, one folder per day, confidence in the filename
    if label == "stuffed_animal":
        day_dir = f"{pi_save_dir}/{dt:%Y-%m-%d}"
        # day_dir = f"{sd_dir}/{dt:%Y-%m-%d}"
        os.makedirs(day_dir, exist_ok=True)
        path = f"{day_dir}/plush_{dt:%H%M%S}_a{plush:.2f}.jpg"
        cv2.imwrite(path, stamp(img.copy(), f"{dt:%Y-%m-%d %H:%M:%S}"))   # timestamp only on the saved file
        log(f"saved {os.path.relpath(path, repo)}")
    return label


def detection_loop():
    motion.clear()
    while True:
        set_phase("idle")
        motion.wait()
        set_phase("triggered")
        # led.on()

        if detect_once() == "stuffed_animal":
            set_phase("scaring")
            deter()
        else:
            log("no plush, staying quiet")

        # after motion sensed, stop PIR sensing for a period of time
        cooldown = timing["cooldown"]
        log(f"[cooldown {cooldown:g}s]")
        end = monotonic() + cooldown
        while (left := end - monotonic()) > 0:
            phase["now"] = f"cooldown {left:.0f}s" if left >= 1 else "cooldown <1s"
            sleep(min(left, 0.25))

        if pir.value:
            phase["now"] = "cooldown (PIR still high)"
        pir.wait_for_no_motion()
        motion.clear()
        # led.off()


# ---- GUI -------------------------------------------------------------------------------------------

VIEW_W, VIEW_H = 640, 360


def to_photo(tk, bgr):
    """BGR numpy frame -> Tk PhotoImage (via binary PPM, which Tk reads without PIL)."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return tk.PhotoImage(data=f"P6 {VIEW_W} {VIEW_H} 255 ".encode() + rgb.tobytes(), format="PPM")


def run_gui():
    import tkinter as tk

    root = tk.Tk()
    root.title("Kachow critter cam")
    root.configure(bg="#202020")

    def spawn(fn, *a):
        threading.Thread(target=fn, args=a, daemon=True).start()

    # video: live | last detection
    vids = tk.Frame(root, bg="#202020")
    vids.pack(padx=8, pady=8)
    blank = tk.PhotoImage(width=VIEW_W, height=VIEW_H)    # with an image set, Label size is in pixels
    live_lbl = tk.Label(vids, bg="black", image=blank)
    det_lbl = tk.Label(vids, bg="black", image=blank, compound="center", fg="#777", text="no detection yet")
    live_lbl.grid(row=0, column=0, padx=4)
    det_lbl.grid(row=0, column=1, padx=4)
    tk.Label(vids, text="Live", fg="#777", bg="#202020").grid(row=1, column=0, pady=(4, 0))
    verdict_lbl = tk.Label(vids, text="Last detection", fg="#777", bg="#202020")
    verdict_lbl.grid(row=1, column=1, pady=(4, 0))

    # status tiles with a button each
    tiles = tk.Frame(root, bg="#202020")
    tiles.pack(padx=8, pady=4, fill="x")

    def manual_sound():
        if not busy["sound"]:
            log("manual: sound")
            spawn(sound)

    def manual_light():
        if not busy["light"] and not outputlight.value:
            log("manual: light")
            spawn(light_on)

    def manual_servo():
        if not busy["servo"]:
            log("manual: servo")
            spawn(servo)

    def manual_motion():
        log("manual: simulated PIR trigger")
        motion.set()

    def manual_all():
        if not busy["deter"]:
            log("manual: ALL (as if plush detected)")
            spawn(deter)

    BG, DIM, FG, ON = "#202020", "#777", "#ddd", "#6ecf7a"

    def flat_button(parent, text, cmd, **kw):
        return tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, highlightthickness=0,
                         bg="#333", fg=FG, activebackground="#444", activeforeground="white",
                         padx=10, pady=4, cursor="hand2", **kw)

    specs = [
        ("PIR", lambda: phase["now"] != "idle", lambda: phase["now"], "Trigger", manual_motion),
        ("Speaker", lambda: busy["sound"], lambda: "playing" if busy["sound"] else "idle", "Play", manual_sound),
        ("Light", lambda: bool(outputlight.value),
         lambda: ("blinking" if busy["light"] else "on" if outputlight.value else "off"), "Flash", manual_light),
        ("Servo", lambda: busy["servo"], lambda: "spinning" if busy["servo"] else "idle", "Spin", manual_servo),
    ]
    indicators = []
    for col, (name, active, text, btn_text, cmd) in enumerate(specs):
        f = tk.Frame(tiles, bg=BG)
        f.grid(row=0, column=col, sticky="nsew", pady=6)
        tiles.columnconfigure(col, weight=1, uniform="tile")
        tk.Label(f, text=name.upper(), fg=DIM, bg=BG, font=("TkDefaultFont", 9)).pack()
        st = tk.Label(f, text="", fg=DIM, bg=BG, font=("TkDefaultFont", 14))
        st.pack(pady=(0, 6))
        flat_button(f, btn_text, cmd).pack()
        indicators.append((active, text, st))

    # settings: one grid, label | control | readout
    sets = tk.Frame(root, bg=BG)
    sets.pack(pady=(4, 2))

    def lbl(text, row, col=0):
        tk.Label(sets, text=text, fg=DIM, bg=BG, font=("TkDefaultFont", 9), anchor="e").grid(
            row=row, column=col, sticky="e", padx=(12, 8), pady=1)

    def slider(row, lo, hi, step, cfg, key, readout=None, name=None, length=260):
        out = tk.Label(sets, text="", fg=DIM, bg=BG, font=("TkFixedFont", 9), width=20, anchor="w")

        def changed(v):
            cfg[key] = round(float(v), 2)
            out.configure(text=readout(cfg[key]) if readout else f"{cfg[key]:.2f}")

        # no built-in value text, so the widget is just trough + handle; bg is the handle colour.
        # digits=4: without it Tk rounds the reported value to the step's decimals (0.75 -> 0.8).
        # lo > hi is allowed and puts lo on the left (used so both servo sliders go stop -> full speed).
        sc = tk.Scale(sets, from_=lo, to=hi, resolution=step, digits=4, orient="horizontal", length=length,
                      command=changed, showvalue=False, width=10, sliderlength=18, bg="#999", troughcolor="#333",
                      activebackground="#ddd", highlightthickness=0, bd=0, sliderrelief="flat")
        sc.set(cfg[key])
        changed(cfg[key])     # Tk only calls `command` when the value moves, so fill the readout now
        sc.grid(row=row, column=1, sticky="w", pady=4)
        sc.bind("<ButtonRelease-1>", lambda e: log(f"{name or key} -> {cfg[key]:g}"))
        sc.bind("<Button-1>", lambda e: sc.focus_set(), add="+")   # then Left/Right arrows step by `step`
        out.grid(row=row, column=2, sticky="w")

    def seconds_box(row, cfg, key, name, col=4, lo=0.5, hi=60, inc=0.5, unit="s"):
        """Number box bound to cfg[key]. Out-of-range or non-numeric text turns red and is not applied;
        on Enter / leaving the box it snaps back to the current value."""
        var = tk.StringVar(value=f"{cfg[key]:g}")
        box = tk.Spinbox(sets, from_=lo, to=hi, increment=inc, textvariable=var, width=6, bg="#333", fg=FG,
                         buttonbackground="#333", relief="flat", insertbackground=FG)

        def parse():
            try:
                v = float(var.get())
            except ValueError:
                return None
            return v if lo <= v <= hi else None

        def changed(*_):
            v = parse()
            box.configure(fg=FG if v is not None else "#e66")
            if v is not None:
                cfg[key] = v

        def commit(_=None):
            if parse() is None:
                log(f"{name}: '{var.get()}' ignored, must be {lo:g}-{hi:g}{unit}")
                var.set(f"{cfg[key]:g}")
            else:
                log(f"{name} -> {cfg[key]:g}{unit}")

        var.set(f"{cfg[key]:g}")   # a Spinbox resets its variable to `from_` when created
        var.trace_add("write", changed)
        box.grid(row=row, column=col, sticky="w")
        box.bind("<Return>", commit)
        box.bind("<FocusOut>", commit)
        box.bind("<ButtonRelease-1>", commit)
        return box

    lbl("YOLO WINDOW (S)", 0)
    seconds_box(0, timing, "detect_window", "YOLO window", col=1, lo=0, hi=30)
    lbl("COOLDOWN (S)", 0, 3)
    seconds_box(0, timing, "cooldown", "cooldown", col=4, lo=0, hi=120)

    lbl("PLUSH CONFIDENCE", 1)
    slider(1, MIN_THRESHOLD, 0.95, 0.05, thresh, "plush", name="plush threshold")

    lbl("SERVO FORWARD", 2)
    slider(2, 1500, 2000, 10, servo_cfg, "fwd_us", lambda v: f"{v:.0f} us", "servo forward us")
    lbl("SECONDS", 2, 3)
    seconds_box(2, servo_cfg, "fwd_seconds", "servo forward seconds")

    lbl("SERVO BACK", 3)
    slider(3, 1500, 1000, 10, servo_cfg, "back_us", lambda v: f"{v:.0f} us", "servo back us")
    lbl("SECONDS", 3, 3)
    seconds_box(3, servo_cfg, "back_seconds", "servo back seconds")

    lbl("LIGHT BLINK", 4)
    slider(4, 0.5, 5.0, 0.25, light_cfg, "hz", lambda v: f"{v:g} Hz", "light blink Hz")
    lbl("DETER LENGTH (S)", 4, 3)
    seconds_box(4, timing, "deter", "deter length", col=4, lo=0.5, hi=60)

    flat_button(root, "Trigger all", manual_all, font=("TkDefaultFont", 11)).pack(pady=(4, 8))

    log_lbl = tk.Label(root, text="", fg=DIM, bg=BG, justify="left", anchor="nw", font=("TkFixedFont", 9),
                       height=5)
    log_lbl.pack(padx=12, pady=(0, 8), fill="x")

    shown = {"det": None}

    def refresh():
        with frame_cond:
            f = latest["frame"]
        live_lbl.img = to_photo(tk, f)          # keep a reference or Tk drops the image
        live_lbl.configure(image=live_lbl.img)

        if last["image"] is not None and last["image"] is not shown["det"]:
            shown["det"] = last["image"]
            det_lbl.img = to_photo(tk, last["image"])
            det_lbl.configure(image=det_lbl.img, text="")
        verdict_lbl.configure(text=("Detecting..." if busy["detect"] else last["verdict"]))

        for active, text, st in indicators:
            st.configure(text=text(), fg=ON if active() else DIM)

        log_lbl.configure(text="\n".join(list(log_lines)[-5:]))
        root.after(66, refresh)

    def on_close(*_):
        outputlight.off()
        os._exit(0)                              # worker threads may be blocked in GPIO/aplay waits

    root.protocol("WM_DELETE_WINDOW", on_close)
    signal.signal(signal.SIGINT, lambda *_: root.after(0, on_close))   # Ctrl+C in the terminal
    refresh()
    root.mainloop()


threading.Thread(target=camera_loop, daemon=True).start()
# No monitor / desktop session (e.g. started at boot by ece449.service): Tk can't open a window, so run
# headless instead of crashing on tk.Tk().
if not args.no_gui and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    log("no display found, running headless (--no-gui)")
    args.no_gui = True
if args.no_gui:
    def stop(*_):
        outputlight.off()                        # don't leave the relay/light on when systemd stops us
        os._exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    detection_loop()
else:
    threading.Thread(target=detection_loop, daemon=True).start()
    run_gui()
