from gpiozero import Device, Servo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep

Device.pin_factory = LGPIOFactory()


def run_servo(seconds=10):
    servo = Servo(
        17,  # GPIO17 = physical pin 11
        initial_value=None,
        min_pulse_width=0.001,
        max_pulse_width=0.002,
    )

    def spin(value, label):
        servo.value = value
        for second in range(seconds):
            print(f"{label}: {second + 1}/{seconds}", flush=True)
            sleep(1)

    try:
        spin(1, "Forward")

        servo.value = 0
        print("Pause", flush=True)
        sleep(1)

        spin(-1, "Reverse")

        servo.value = 0
        print("Stopped", flush=True)
        sleep(1)
    finally:
        servo.close()


if __name__ == "__main__":
    run_servo(seconds=10)
