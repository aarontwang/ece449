from gpiozero import Device, MotionSensor, LED, AngularServo
# from picamzero import Camera
#from gpiozero.pins.lgpio import LGPIOFactory
from signal import pause
from time import sleep
import os
from datetime import datetime

GPIO.setmode(GPIO.BOARD)
GPIO.setup(18, GPIO.OUT)

pwm=GPIO.PWM(18, 50)

pwm.start(0)

from picamera2 import Picamera2
from ultralytics import YOLO


servo = AngularServo(18)

# set home directory
home_dir = os.environ['HOME']

def SetAngle(angle):
	duty = angle / 18 + 2
	GPIO.output(03, True)
	pwm.ChangeDutyCycle(duty)
	sleep(1)
	GPIO.output(03, False)
	pwm.ChangeDutyCycle(0)

SetAngle(90)
pwm.stop()
GPIO.cleanup()
