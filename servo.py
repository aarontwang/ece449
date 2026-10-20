from gpiozero import Device, MotionSensor, LED, AngularServo
# from picamzero import Camera
#from gpiozero.pins.lgpio import LGPIOFactory
from signal import pause
from time import sleep
import os
from datetime import datetime

<<<<<<< HEAD
#from picamera2 import Picamera2
#from ultralytics import YOLO
=======
GPIO.setmode(GPIO.BOARD)
GPIO.setup(18, GPIO.OUT)

pwm=GPIO.PWM(18, 50)

pwm.start(0)

from picamera2 import Picamera2
from ultralytics import YOLO
>>>>>>> 986585d9d54552b29e32c8be5b0182356a756825


servo = AngularServo(18)

# set home directory
home_dir = os.environ['HOME']

<<<<<<< HEAD
while True:
  servo.angle = 0
  sleep(2)
  servo.angle = 90
  sleep(2)
=======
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
>>>>>>> 986585d9d54552b29e32c8be5b0182356a756825
