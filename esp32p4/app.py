"""PIR-triggered camera for the FireBeetle 2 ESP32-P4 AI kit: scream + servo when a stuffed animal
(and no human) is in the photo. Port of ../pir_camera_animal.py to DFRobot's MicroPython firmware.

This is the application; the board's main.py imports it at boot unless a file named `dev` exists
(python esp32p4/deploy.py --dev). Reason: on this firmware only the FIRST camera.init() after a hard
reset delivers pictures; any later init() (after deinit, or after Ctrl-C) returns all-black frames.
So the app must own the one init per boot, and test scripts need an idle board (deploy.py --run
sets the dev flag and hard-resets before running).

Flow per PIR trigger (same as the Pi version):
    LED on -> camera.capture() -> jpeg decode -> espdl.CocoDetector -> rules.decide()
    -> stuffed_animal: servo sweeps while N_SOUNDS screams play, else stay quiet
    -> annotated JPEG saved to /sd/images/result_<time>_<label>_p<..>_a<..>.jpg
    -> COOLDOWN_S, wait for PIR to drop, LED off

Model: the firmware's built-in YOLO11n COCO detector (80 classes). Your custom raccoon/squirrel/
groundhog model cannot be loaded into it, so "stuffed animal" = COCO class 77 "teddy bear", and
"human" = class 0 "person". On the laptop a COCO yolov8s found a teddy bear >= 0.3 in 58/58 of the
indoor photos; the on-board YOLO11n is smaller, so expect to tune ANIMAL_THRESHOLD after a few runs.

The camera is released in a finally block: the ESP32-P4 has one CSI controller and a soft reset does
not free it, so without camera.deinit() any later camera.init() (e.g. mpremote run test_capture.py)
fails with "CSI init failed" until the board is hard-reset.
"""
import gc
import os
import random
import time

import camera
from espdl import CocoDetector
from jpeg import Decoder, Encoder
from machine import Pin, RTC, SDCard

import rules
from imgutil import draw_rectangle, jpeg_dimensions
from servo import Servo
from sound import play_wav

try:                                   # test_always_scare.py injects this before importing app
    from testflags import SCARE_ALWAYS
except ImportError:                    # ... or a `scare_always` file on the flash (deploy.py --always-scare)
    SCARE_ALWAYS = "scare_always" in os.listdir("/")

# ------------------------------------------------------------------ pins (check expansion board labels)
PIR_PIN = 23          # PIR OUT (3.3 V logic). NOT GPIO 4: it is the JTAG MTMS pad with a default pull-up and
                     # reads a constant 1. Also avoid 9/12/14-19 (Wi-Fi + mic), 39-45 (TF card), 24/25 (USB).
LED_PIN = 3          # on-board LED on the FireBeetle 2 ESP32-P4
LIGHT_PIN = 52       # external light, switched together with the LED (via a MOSFET/relay if it is more than one LED)
SERVO_PIN = 50       # servo signal (servo power from 5 V, common GND)
# I2S amplifier pins (20/21/22) live in sound.py

# ------------------------------------------------------------------ behaviour (same as the Pi script)
HUMAN_THRESHOLD = 0.5    # min person-box score to count as a human present -> stay quiet
MIN_AREA = 0.01          # ignore person boxes under 1% of the frame (far-away pedestrians)
ANIMAL_THRESHOLD = 0.3   # min teddy-bear-box score for the scare
N_SOUNDS = 3
SOUND_DIRS = ("/sd/sounds", "/sounds")   # 16-bit WAVs; TF card folder first, then the board flash
                                         # (filled by: python esp32p4/deploy.py --sounds <wav files>)
COOLDOWN_S = 5
SAVE_DIR_SD = "/sd/images"      # used when a TF card is present
SAVE_DIR_FLASH = "/images"      # fallback on the board's own flash ...
MAX_FLASH_IMAGES = 20            # ... keeping only the newest N (a 640x480 JPEG is ~60-100 KB)
MIN_FREE_KB = 300                # stop saving to flash below this much free space

# ------------------------------------------------------------------ setup
pir = Pin(PIR_PIN, Pin.IN, Pin.PULL_DOWN)
led = Pin(LED_PIN, Pin.OUT, value=0)
light = Pin(LIGHT_PIN, Pin.OUT, value=0)


def lights(on):
    led.value(on)
    light.value(on)
servo = Servo(SERVO_PIN)         # moved to REST_ANGLE by servo_rest() below, once it is defined

# TF card is optional and hot-swappable: every save re-checks it (see sd_dir()), so a card pulled
# between runs falls back to the flash and a card inserted later is picked up without a reboot.
_sd = None                        # SDCard object while a card is mounted at /sd


def _sd_unmount():
    global _sd
    try:
        os.umount("/sd")
    except Exception:
        pass
    try:
        if _sd:
            _sd.deinit()
    except Exception:
        pass
    _sd = None


def sd_dir():
    """Return SAVE_DIR_SD if a TF card is mounted and readable right now, else SAVE_DIR_FLASH.
    Mounts a newly inserted card; unmounts one that stopped answering."""
    global _sd
    if _sd is not None:
        try:
            os.listdir("/sd")             # still there?
            return SAVE_DIR_SD
        except Exception:
            print("TF card gone; saving to the flash")
            _sd_unmount()
    try:
        card = SDCard(slot=0, width=4, sck=43, cmd=44, data=(39, 40, 41, 42))
        os.mount(card, "/sd")
        _sd = card
        try:
            os.mkdir(SAVE_DIR_SD)
        except OSError:
            pass
        print("TF card mounted at /sd")
        return SAVE_DIR_SD
    except Exception as e:
        try:
            card.deinit()
        except Exception:
            pass
        return SAVE_DIR_FLASH


try:
    os.mkdir(SAVE_DIR_FLASH)
except OSError:
    pass  # exists
SAVE_DIR = sd_dir()
if SAVE_DIR == SAVE_DIR_FLASH:
    print("no TF card; saving up to %d photos in %s on the flash" % (MAX_FLASH_IMAGES, SAVE_DIR))

rtc = RTC()

# Set once the camera is up (see the try block at the bottom); the functions below read them at call time.
WIDTH = HEIGHT = 0
decoder = encoder = detector = None


def find_sounds():
    files = []
    for d in SOUND_DIRS:
        try:
            files += [d + "/" + f for f in os.listdir(d) if f.lower().endswith(".wav")]
        except OSError:
            pass  # folder not there
    return files


SOUNDS = find_sounds()
if rtc.datetime()[0] < 2024:
    print("clock not set (power cycled?): run deploy.py --standalone to sync it from the PC")
print("human>=%.2f (area>=%.2f)  animal>=%.2f  sounds=%d x %d files %s"
      % (HUMAN_THRESHOLD, MIN_AREA, ANIMAL_THRESHOLD, N_SOUNDS, len(SOUNDS), SOUNDS))
if not SOUNDS:
    print("WARNING: no .wav found in %s; the scare will be servo-only" % (SOUND_DIRS,))
if SCARE_ALWAYS:
    print("TEST MODE: scaring on every motion trigger, whatever the detector says")


def timestamp():
    """YYYYMMDD_HHMMSS from the RTC.  deploy.py sets the clock from the PC before each reset; after a
    power cycle it restarts at 2000-01-01, so such names are prefixed 'noclock_' plus seconds since
    boot (they still sort in capture order for pruning)."""
    y, mo, d, _wd, h, mi, s, _us = rtc.datetime()
    if y < 2024:
        return "noclock_%07d" % (time.ticks_ms() // 1000)
    return "%04d%02d%02d_%02d%02d%02d" % (y, mo, d, h, mi, s)


def wait_for(pin, level):
    while pin.value() != level:
        time.sleep_ms(50)


REST_ANGLE = 0                   # where the bird sits between scares
SETTLE_MS = 1500                 # time for the servo to travel back to REST_ANGLE before the pulses stop
STEP_MS = 1000                   # one servo step / one light flip per second during the scare
SWEEPS = ((-90, 0, 90, 0), (90, 0, -90, 0))   # alternate: each trigger starts toward the opposite end,
_sweep_n = 0                                   # so the net travel over two scares cancels out


def servo_rest():
    """Drive the servo to REST_ANGLE, give it time to get there, then detach so it does not buzz."""
    servo.stop()
    time.sleep_ms(50)
    servo.angle(REST_ANGLE)
    time.sleep_ms(SETTLE_MS)
    servo.detach()
    print("servo at rest (%+d)" % REST_ANGLE)


servo_rest()                     # start every boot with the bird in its rest position


class Sweep:
    """Cooperative servo + light stepper.  tick() is called from the main loop between audio chunks
    (sound.play_wav(on_chunk=...)) and from the idle loops; whenever STEP_MS has passed it moves the
    servo to the next position and flips the light.  Neither machine.Timer callbacks nor a _thread got
    to run while the main loop was blocked in the I2S write on this firmware, so the main loop does
    the stepping itself."""

    def __init__(self, positions):
        self.positions = positions
        self.i = 0
        self.t = time.ticks_ms()
        self.apply()

    def apply(self):
        servo.angle(self.positions[self.i % len(self.positions)])
        light.value(1 if self.i % 2 == 0 else 0)

    def tick(self):
        if time.ticks_diff(time.ticks_ms(), self.t) >= STEP_MS:
            self.t = time.ticks_add(self.t, STEP_MS)
            self.i += 1
            self.apply()

    def idle(self, ms):
        """Sleep for ms while still stepping (used when there is no sound to play)."""
        t_end = time.ticks_add(time.ticks_ms(), ms)
        while time.ticks_diff(t_end, time.ticks_ms()) > 0:
            self.tick()
            time.sleep_ms(20)


def scare():
    """Sounds play chunk by chunk in the foreground; between chunks the servo steps and the light
    flips (see Sweep).  The sweep direction alternates on every trigger."""
    global _sweep_n
    positions = SWEEPS[_sweep_n % len(SWEEPS)]
    _sweep_n += 1
    print("servo sweep starting toward %+d" % positions[0])
    sd_dir()                             # (re)mount / drop the TF card before looking for sounds on it
    sounds = find_sounds() or SOUNDS     # card pulled between runs -> flash copies, if any
    sweep = Sweep(positions)
    try:
        if not sounds:
            sweep.idle(3000)
        for _ in range(N_SOUNDS):
            play_wav(random.choice(sounds), on_chunk=sweep.tick)   # a random clip each time
    except Exception as e:            # bad WAV / no DAC wired: still finish the sweep
        print("sound failed:", e)
        sweep.idle(3000)
    finally:
        servo_rest()
        light.value(0)                   # light off again after the scare


def free_kb(path):
    st = os.statvfs(path)
    return st[0] * st[3] // 1024


def prune_flash_images():
    """Keep only the newest MAX_FLASH_IMAGES-1 files so the next save fits (names sort by time)."""
    names = sorted(f for f in os.listdir(SAVE_DIR_FLASH) if f.endswith(".jpg"))
    for f in names[: max(0, len(names) - (MAX_FLASH_IMAGES - 1))]:
        os.remove(SAVE_DIR_FLASH + "/" + f)


def _write_photo(directory, jpeg, label, person, plush):
    if directory == SAVE_DIR_FLASH:
        prune_flash_images()
        if free_kb("/") < MIN_FREE_KB:
            return "(skipped: only %d KB free on flash)" % free_kb("/")
    name = "%s/result_%s_%s_p%.2f_a%.2f.jpg" % (directory, timestamp(), label, person, plush)
    with open(name, "wb") as f:
        f.write(jpeg)
    return name


def save_annotated(framebuffer, results, label, person, plush):
    """Draw the boxes, encode once, save to the TF card if one is in right now, else to the flash.
    A write that fails on the card (pulled mid-run) is retried on the flash."""
    global SAVE_DIR
    for r in results:
        color = (0, 0, 255) if r["category"] == rules.PERSON else (255, 0, 0)
        x1, y1, x2, y2 = r["box"]
        draw_rectangle(framebuffer, WIDTH, HEIGHT, x1, y1, x2, y2, color)
    jpeg = encoder.encode(framebuffer)
    SAVE_DIR = sd_dir()
    if SAVE_DIR == SAVE_DIR_SD:
        try:
            return _write_photo(SAVE_DIR_SD, jpeg, label, person, plush)
        except Exception as e:
            print("write to TF card failed (%s); saving to the flash" % e)
            _sd_unmount()
            SAVE_DIR = SAVE_DIR_FLASH
    return _write_photo(SAVE_DIR_FLASH, jpeg, label, person, plush)


MIN_FRAME_BYTES = 8000             # a real 800x640 JPEG is 30-60 KB; the all-zero dud is 10,644
CAPTURE_TRIES = 5
DECODE_PAD = 16384                 # zero bytes appended after the JPEG before decoding, see capture_frame


def capture_frame(decoder=None):
    """camera.capture() copied out of the driver buffer, checked, and (when a decoder is given)
    decoded -- all inside one retry loop.  Returns the JPEG bytes, or the RGB888 framebuffer when
    a decoder is passed.

    Firmware quirk (measured with test_idle.py / test_decode_pad.py): the firmware's software JPEG
    decoder reads past the end of the input buffer and, depending on the frame's content, raises
    'JPEG decoding failed: Input data not enough' on perfectly valid frames (Pillow decodes them).
    Those frames decode correctly once 400-1300 zero bytes follow the EOI marker, so every frame is
    padded with DECODE_PAD zeros before decoding.  The retry loop stays as a safety net."""
    why = "capture() returned nothing"
    for attempt in range(1, CAPTURE_TRIES + 1):
        img = camera.capture()
        b = bytes(img) if img else b""
        del img
        n = len(b)
        ok = n >= MIN_FRAME_BYTES and b[0] == 0xFF and b[1] == 0xD8 and b[-2] == 0xFF and b[-1] == 0xD9
        if ok and decoder is None:
            return b
        if ok:
            try:
                framebuffer = bytearray(decoder.decode(b + bytes(DECODE_PAD)))
                del b
                return framebuffer
            except Exception as e:
                why = "decode failed on %d bytes: %s" % (n, e)
        elif n:
            why = "%d bytes, SOI %s, EOI %s" % (n, "ok" if b[0] == 0xFF and b[1] == 0xD8 else "missing",
                                               "ok" if b[-2] == 0xFF and b[-1] == 0xD9 else "missing")
        del b
        gc.collect()
        print("bad frame (try %d/%d): %s" % (attempt, CAPTURE_TRIES, why))
        time.sleep_ms(300)
    raise ValueError("no usable frame after %d tries (%s)" % (CAPTURE_TRIES, why))


# ------------------------------------------------------------------ camera + main loop
# Everything from camera.init() on is inside try/finally so that Ctrl-C (mpremote) or any error
# releases the CSI controller.
camera.init()
try:
    time.sleep(2)                       # sensor auto-exposure settles
    probe = capture_frame()
    WIDTH, HEIGHT = jpeg_dimensions(probe)
    print("camera frame %dx%d" % (WIDTH, HEIGHT))
    del probe

    decoder = Decoder()
    encoder = Encoder(width=WIDTH, height=HEIGHT, pixel_format="RGB888")
    detector = CocoDetector(width=WIDTH, height=HEIGHT)

    print("wait 5s")
    time.sleep(5)
    print("ready" + (" -- TEST MODE: scaring on every trigger" if SCARE_ALWAYS else " -- normal detection"))

    while True:
        wait_for(pir, 1)
        print("motion")
        led.value(1)                 # indicator only; the external light stays off for the photo

        t0 = time.ticks_ms()
        try:
            framebuffer = capture_frame(decoder)
        except Exception as e:           # no usable frame in CAPTURE_TRIES: skip this trigger, keep running
            print("capture failed:", e)
            gc.collect()
            time.sleep(1)
            wait_for(pir, 0)
            lights(0)
            continue
        results = detector.run(framebuffer) or []   # None when nothing is found
        label, person, plush = rules.decide(results, WIDTH, HEIGHT, HUMAN_THRESHOLD, MIN_AREA, ANIMAL_THRESHOLD)
        print("%s  (person %.2f, plush %.2f, %d ms)  boxes: %s"
              % (label, person, plush, time.ticks_diff(time.ticks_ms(), t0), rules.describe(results)))

        if label == "stuffed_animal":
            print("Kachow")
            scare()
        elif SCARE_ALWAYS:
            print("Kachow (test mode: classified %s, scaring anyway)" % label)
            scare()
        else:
            print("staying quiet")

        try:
            print("saved", save_annotated(framebuffer, results, label, person, plush))
        except Exception as e:
            print("save failed:", e)
        del framebuffer, results
        gc.collect()

        time.sleep(COOLDOWN_S)           # ignore the PIR for a while after a trigger
        wait_for(pir, 0)
        lights(0)
        print("motion stopped")
finally:
    camera.deinit()
    lights(0)
    servo.detach()
    print("camera released")
