"""PIR-triggered camera that plays the scare sound only when a stuffed animal (not a human) is in the photo.

Copy of pir_camera.py using the YOLOv8-World NCNN export (yolov8s-worldv2_ncnn_model, classes
person / stuffed animal / plush toy / teddy bear). Same rule as classify.py: a person box with
confidence >= THRESHOLD covering >= MIN_AREA of the frame means human -> stay silent. Anything else
(a plush alone, or only far-away pedestrians) -> play sound. Thresholds come from configs/classifier.yaml.
"""
from gpiozero import Device, MotionSensor, LED
# from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import os
from datetime import datetime

import yaml
from picamera2 import Picamera2
from ultralytics import YOLO

from sound import play_sound


# Device.pin_factory = LGPIOFactory()
pir = MotionSensor(12)
led = LED(16)
led.off()

home_dir = os.environ['HOME']
repo = f"{home_dir}/ece449"

# classifier rule (same file classify.py uses; edit there to tune both)
with open(f"{repo}/configs/classifier.yaml") as f:
    cfg = yaml.safe_load(f)
THRESHOLD = float(cfg.get("threshold", 0.5))   # min person-box confidence
MIN_AREA = float(cfg.get("min_area", 0.01))    # min person-box area as a fraction of the frame
IMGSZ = int(cfg.get("imgsz", 640))

# configure camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (4608, 2592)}))
picam2.start()

# load the YOLOv8-World NCNN classifier (prompts baked in by export.py)
model = YOLO(f"{repo}/yolov8s-worldv2_ncnn_model")
PERSON = [i for i, n in model.names.items() if n == "person"][0]
print(f"classes: {model.names}  person id={PERSON}  threshold={THRESHOLD} min_area={MIN_AREA}")


def human_conf(result) -> float:
    """Best confidence of a person box that is large enough; 0.0 if none."""
    best = 0.0
    boxes = result.boxes
    for c, p, (w, h) in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xywhn[:, 2:].tolist()):
        if int(c) == PERSON and w * h >= MIN_AREA and p > best:
            best = p
    return best


print("wait 5s")
sleep(5)
print("ready")

while True:
    pir.wait_for_motion()

    print("motion")
    led.on()

    # take photo and classify it
    frame = picam2.capture_array()
    results = model(frame, imgsz=IMGSZ, conf=0.01, verbose=False)
    result = results[0]
    conf = human_conf(result)
    label = "human" if conf >= THRESHOLD else "stuffed_animal"
    print(f"{label}  (person conf {conf:.2f}; boxes {[model.names[int(c)] for c in result.boxes.cls.tolist()]})")

    if label == "stuffed_animal":
        print("Kachow")
        play_sound()
    else:
        print("human present, staying quiet")

    # save annotated image, label in the filename
    dt = datetime.now()
    result.save(filename=f"{repo}/images/result_{dt:%Y%m%d_%H%M%S}_{label}_{conf:.2f}.jpg")

    # after motion sensed, stop PIR sensing for a period of time
    sleep(5)

    pir.wait_for_no_motion()
    led.off()
    print("motion stopped")
