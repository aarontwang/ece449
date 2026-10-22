from gpiozero import Device, MotionSensor, LED, AngularServo
# from picamzero import Camera
from gpiozero.pins.lgpio import LGPIOFactory
from signal import pause
from time import sleep
import os
from datetime import datetime
import RPi.GPIO as GPIO

GPIO.setmode(GPIO.BOARD)
GPIO.setup(12, GPIO.OUT)

pwm=GPIO.PWM(12, 50)

pwm.start(5)
#sleep(5)



#servo = AngularServo(18, min_angle = 0, max_angle = 180, min_pulse_width = 0.0005, max_pulse_width = 0.0025)

# set home directory
#home_dir = os.environ['HOME']

while True:
	#servo.angle = -90
	#sleep(1)
	#servo.angle = 0
	#sleep(1)
	pwm.ChangeDutyCycle(7.5)
	sleep(1)
	pwm.ChangeDutyCycle(2.5)
	#GPIO.output(18, False)

#SetAngle(90)
pwm.stop()
GPIO.cleanup()
