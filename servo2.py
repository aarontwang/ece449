from gpiozero import Device, MotionSensor, LED, Servo
# from picamzero import Camera
from gpiozero.pins.lgpio import LGPIOFactory
from signal import pause
from time import sleep
import os
from datetime import datetime
import RPi.GPIO as GPIO


GPIO.setmode(GPIO.BOARD)
GPIO.setup(18, GPIO.OUT)

#GPIO.PWM(18, 50)

#pwm.start(1)
#sleep(5)



servo = Servo(18)

# set home directory
#home_dir = os.environ['HOME']

#while True:
	#servo.angle = -90
	#sleep(1)
	#servo.angle = 0
	#sleep(1)
	#pwm.ChangeDutyCycle(1)
	#sleep(1)
	#pwm.ChangeDutyCycle(2.5)
	#GPIO.output(18, False)

#SetAngle(90)
#pwm.stop()
GPIO.cleanup()
