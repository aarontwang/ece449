from gpiozero import Device, AngularServo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import warnings
from gpiozero.exc import PWMSoftwareFallback

warnings.filterwarnings("ignore", category=PWMSoftwareFallback)

Device.pin_factory = LGPIOFactory()  


def run_servo(stop=None):
    """Sweep -90 -> 0 -> 90. With a threading.Event `stop`, keep sweeping until it is set."""
    # BCM GPIO18 = physical pin 12
    servo = AngularServo(
        17,
        min_angle=-90, max_angle=90,
        min_pulse_width=0.0005,
        max_pulse_width=0.0025,
    )

    print("running servo")
    while True:
        for angle in (-90, 0, 90):
            servo.angle = angle
            sleep(1)
            if stop is not None and stop.is_set():
                break
        if stop is None or stop.is_set():
            break
    servo.detach()
    servo.close()
    print("done running servo")
