from gpiozero import Device, AngularServo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import warnings
from gpiozero.exc import PWMSoftwareFallback

warnings.filterwarnings("ignore", category=PWMSoftwareFallback)

Device.pin_factory = LGPIOFactory()  

# BCM GPIO18 = physical pin 12
servo = AngularServo(
    17,
    min_angle=-90, max_angle=90,
    min_pulse_width=0.0005,   
    max_pulse_width=0.0025,
)
print("running servo")
try:
    while True:
        servo.angle = -90
        sleep(1)
        servo.angle = 0
        sleep(1)
        servo.angle = 90
        sleep(1)

except KeyboardInterrupt:
    print("stop running")
    servo.detach()
