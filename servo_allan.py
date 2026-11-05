from gpiozero import Device, Servo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep

Device.pin_factory = LGPIOFactory()


def run_servo(stop=None, seconds=2):
    servo = Servo(
        17,  # GPIO17 = physical pin 11
        initial_value=None,
        min_pulse_width=0.001,
        max_pulse_width=0.002,
    )

    neutral = 0  # Adjust slightly if it creeps when stopped
    speed = 0.7  # 0 to 1; increase for faster rotation

    def wait(duration):
        if stop is not None:
            return stop.wait(duration)
        sleep(duration)
        return False

    try:
        if stop is not None and stop.is_set():
            return

        print("Forward")
        servo.value = speed
        if wait(seconds):
            return

        servo.value = neutral
        if wait(0.5):
            return

        print("Reverse")
        servo.value = -speed
        if wait(seconds):
            return

    finally:
        servo.value = neutral
        sleep(0.2)
        servo.close()
        print("Done")
