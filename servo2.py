from gpiozero import Device, AngularServo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep

Device.pin_factory = LGPIOFactory()  # needed on Pi 5; fine on Pi 4 too

# BCM GPIO18 = physical pin 12
servo = AngularServo(
    18,
    min_angle=-90, max_angle=90,
    min_pulse_width=0.0005,   # adjust to your servo's datasheet
    max_pulse_width=0.0025,
)

try:
    while True:
        servo.angle = -90
        sleep(1)
        servo.angle = 0
        sleep(1)
        servo.angle = 90
        sleep(1)
