"""PIR-triggered camera that plays the scare sound only when a stuffed animal, and no human, is in the photo.

Copy of pir_camera.py using one NCNN model: the YOLO26s fine-tune on the 2-class dataset
(yolo26s_ncnn_model/, classes 0 'stuffed animal' / 1 'person', trained by slurm/train_yolo26s.sbatch and
exported with `python export.py --weights runs/detect/yolo26s_<jobid>/weights/best.pt`).
Run `python pir_camera_animal_light.py --model world` to use the YOLOv8-World export instead.
  * human:   a person box with confidence >= HUMAN_THRESHOLD covering >= MIN_AREA of the frame
             (same rule as classify.py / configs/classifier_binary.yaml) -> stay silent
  * plush:   otherwise, a stuffed-animal box with confidence >= ANIMAL_THRESHOLD -> play sound
  * nothing: no box above either threshold (e.g. a false PIR trigger) -> stay silent
decide() looks up the class named `person` and treats every other class as a plush, so any 2-class
NCNN export (the earlier YOLOv8-World one in yolov8s-worldv2_ncnn_model/ included) drops in via MODEL.
"""
from gpiozero import Device, MotionSensor, LED, DigitalOutputDevice
# from gpiozero.pins.lgpio import LGPIOFactory
from time import perf_counter, sleep
import argparse
import os
import threading
from datetime import datetime
from datetime import time
from zoneinfo import ZoneInfo

from picamera2 import Picamera2
from ultralytics import YOLO

from monitor import Monitor
from sound import play_sound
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
mon = Monitor(f"{repo}/state")   # status.json + events.jsonl for dashboard/server.py

# --model picks the NCNN export. Both have a 'person' class and only plush classes otherwise, so decide() is the same.
MODELS = {
    "yolo26s": f"{repo}/yolo26s_ncnn_model",            # YOLO26s fine-tune on data_binary (default)
    "world": f"{repo}/yolov8s-worldv2_ncnn_model",      # zero-shot YOLOv8-World, prompts baked in by export.py
}
ap = argparse.ArgumentParser(description="PIR-triggered plush detector")
ap.add_argument("--model", default="world", metavar="NAME|PATH",
                help=f"one of {', '.join(MODELS)} or a path to an NCNN model folder / .pt (default: world)")
args = ap.parse_args()
MODEL = MODELS.get(args.model, args.model)
HUMAN_THRESHOLD = 0.5    # min person-box confidence to count as a human present
MIN_AREA = 0.01          # ignore person boxes under 1% of the frame (far-away pedestrians)
ANIMAL_THRESHOLD = 0.3   # min stuffed-animal-box confidence for the sound
IMGSZ = 640
# Only boxes above the lower threshold can change the verdict. A lower floor (e.g. 0.01) makes the
# model emit thousands of candidates and NMS on the Pi CPU exceeds its 2 s limit ('NMS time limit
# exceeded'), after which the result may be incomplete.
CONF_FLOOR = min(HUMAN_THRESHOLD, ANIMAL_THRESHOLD)
MAX_DET = 20

# Relay control
TRIGGER_PIN = 22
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
PERSON = [i for i, n in model.names.items() if n == "person"][0]
print(f"classes: {model.names}  human>={HUMAN_THRESHOLD} (area>={MIN_AREA})  animal>={ANIMAL_THRESHOLD}")
mon.set(state="starting", model=os.path.basename(MODEL), classes=list(model.names.values()),
        human_threshold=HUMAN_THRESHOLD, animal_threshold=ANIMAL_THRESHOLD, min_area=MIN_AREA, imgsz=IMGSZ)

# init model
frame = picam2.capture_array()
result = model(frame, imgsz=IMGSZ, conf=CONF_FLOOR, max_det=MAX_DET, verbose=False)[0]

def decide(result) -> tuple[str, float, float]:
    """Return (label, best person conf, best plush conf) for one prediction result."""
    person = plush = 0.0
    b = result.boxes
    for c, p, (w, h) in zip(b.cls.tolist(), b.conf.tolist(), b.xywhn[:, 2:].tolist()):
        if int(c) == PERSON:
            if w * h >= MIN_AREA:
                person = max(person, p)
        else:
            plush = max(plush, p)
    if plush >= ANIMAL_THRESHOLD:
        return "stuffed_animal", person, plush
    if person >= HUMAN_THRESHOLD:
        return "human", person, plush
    return "nothing", person, plush

# light controlling function
def light_on():
    outputlight.on()
    sleep(5)
    outputlight.off()

print("wait 5s")
sleep(5)
print("ready")
mon.set(state="waiting")

while True:
    pir.wait_for_motion()

    print("motion")
    mon.set(state="motion", last_motion=datetime.now().timestamp())
    # led.on()

    # if between 5pm and 7:30am and motion is detected, turn on light before picture
    ny_now = datetime.now(ZoneInfo("America/New_York"))
    print(ny_now)

    sunset = time(17, 0, 0)
    sunrise = time(7, 30, 0)
    light = ny_now.time() >= sunset or ny_now.time() <= sunrise
    if light:
        outputlight.on()
        sleep(0.5)

    # take photo and classify it
    frame = picam2.capture_array()

    # turn off light
    sleep(0.5)
    outputlight.off()

    t0 = perf_counter()
    result = model(frame, imgsz=IMGSZ, conf=CONF_FLOOR, max_det=MAX_DET, verbose=False)[0]
    inference_ms = (perf_counter() - t0) * 1000
    label, person, plush = decide(result)
    print(f"{label}  (person {person:.2f}, plush {plush:.2f})")

    if label == "stuffed_animal":
        print("Kachow")
        # servo and sounds at the same time: the servo sweeps back and forth in a background
        # thread until the main thread has finished playing the sounds
        stop_servo = threading.Event()
        servo_thread = threading.Thread(target=run_servo, args=(stop_servo,), daemon=True)
        servo_thread.start()
        for _ in range(3):
            play_sound()
            light_on()
        stop_servo.set()
        servo_thread.join()
    else:
        print("staying quiet")

    # save annotated image, verdict in the filename
    dt = datetime.now()
    image_name = f"result_{dt:%Y%m%d_%H%M%S}_{label}_p{person:.2f}_a{plush:.2f}.jpg"
    # result.save(filename=f"{sd_dir}/{image_name}")
    result.save(filename=f"{pi_save_dir}/{image_name}")
    mon.event(time=dt.timestamp(), label=label, person=round(person, 3), plush=round(plush, 3), image=image_name,
              inference_ms=round(inference_ms), light=light, model=os.path.basename(MODEL))
    mon.set(state="cooldown", last_verdict=label, last_event=dt.timestamp(), last_image=image_name,
            events=mon.status.get("events", 0) + 1)

    # after motion sensed, stop PIR sensing for a period of time
    sleep(5)

    pir.wait_for_no_motion()
    # led.off()
    print("motion stopped")
    mon.set(state="waiting")
