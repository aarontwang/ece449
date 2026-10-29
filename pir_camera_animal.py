"""PIR-triggered camera that plays the scare sound only when a stuffed animal is in the photo.

Copy of pir_camera.py using one NCNN model: the trained raccoon/squirrel/groundhog detector
(runs/detect/yolov8s_59054791/weights/best_ncnn_model). The sound plays when any animal box scores
>= THRESHOLD. Humans and empty frames produce no box above the threshold, so they stay silent
(measured: a box >= 0.5 in 273/273 plush photos, at most 0.19 on people-only photos).
Caveat: a person carrying a plush still triggers the sound, since this model has no person class.
"""
from gpiozero import Device, MotionSensor, LED
# from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import os
from datetime import datetime

from picamera2 import Picamera2
from ultralytics import YOLO

from sound import play_sound


# Device.pin_factory = LGPIOFactory()
pir = MotionSensor(12)
led = LED(16)
led.off()

home_dir = os.environ['HOME']
repo = f"{home_dir}/ece449"

MODEL = f"{repo}/runs/detect/yolov8s_59054791/weights/best_ncnn_model"
THRESHOLD = 0.5      # min animal-box confidence for the sound; lower = more sensitive
IMGSZ = 640

# configure camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (4608, 2592)}))
picam2.start()

model = YOLO(MODEL)
print(f"classes: {model.names}  threshold={THRESHOLD}")

print("wait 5s")
sleep(5)
print("ready")

while True:
    pir.wait_for_motion()

    print("motion")
    led.on()

    # take photo and look for a stuffed animal
    frame = picam2.capture_array()
    result = model(frame, imgsz=IMGSZ, conf=0.01, verbose=False)[0]
    boxes = [(model.names[int(c)], p) for c, p in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())]
    name, conf = max(boxes, key=lambda b: b[1], default=("nothing", 0.0))
    label = name if conf >= THRESHOLD else "nothing"
    print(f"{label}  (best box {name} {conf:.2f})")

    if label != "nothing":
        print("Kachow")
        play_sound()
    else:
        print("no stuffed animal, staying quiet")

    # save annotated image, verdict in the filename
    dt = datetime.now()
    result.save(filename=f"{repo}/images/result_{dt:%Y%m%d_%H%M%S}_{label}_{conf:.2f}.jpg")

    # after motion sensed, stop PIR sensing for a period of time
    sleep(5)

    pir.wait_for_no_motion()
    led.off()
    print("motion stopped")
