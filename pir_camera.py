from gpiozero import Device, MotionSensor, LED
# from picamzero import Camera
#from gpiozero.pins.lgpio import LGPIOFactory
from signal import pause
from time import sleep
import os
from datetime import datetime

from picamera2 import Picamera2
from ultralytics import YOLO

from sound import play_sound


# Device.pin_factory = LGPI0Factory()
pir = MotionSensor(12)
led = LED(16)
led.off()

# set home directory
home_dir = os.environ['HOME']

# configure camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format":"RGB888", "size": (4608, 2592)}))
picam2.start()

# load YOLO model
# model = YOLO(os.path.expanduser("~/ece449/runs/detect/yolov8s_59054791/weights/best_ncnn_model"))
model = YOLO(os.path.expanduser("~/ece449/yolov8s_ncnn_model"))

print("wait 5s")
sleep(5)
print("ready")

while True:
    pir.wait_for_motion()
    
    print("Kachow")
    led.on()
    
    play_sound()
    play_sound()
    play_sound()
    
    # take photo
    frame = picam2.capture_array()
    
    # perform classification
    results = model(frame)
    print(results[0].boxes.cls.tolist())
    
    # save results image
    dt = datetime.now()
    for i, result in enumerate(results):
        result.save(filename=f"{home_dir}/ece449/images/result_{dt:%Y%m%d_%H%M%S}_{i}.jpg")
    
    # after motion sensed, stop PIR sensing for period of time
    sleep(5)
    
    # turn off led
    pir.wait_for_no_motion()
    led.off()
    print("motion stopped")
