from gpiozero import Device, MotionSensor, LED, AngularServo
# from picamzero import Camera
#from gpiozero.pins.lgpio import LGPIOFactory
from signal import pause
from time import sleep
import os
from datetime import datetime

#from picamera2 import Picamera2
#from ultralytics import YOLO


servo = AngularServo(18)

# set home directory
home_dir = os.environ['HOME']

while True:
  servo.angle = 0
  sleep(2)
  servo.angle = 90
  sleep(2)
