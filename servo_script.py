from gpiozero import Device, AngularServo, Servo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import warnings
from gpiozero.exc import PWMSoftwareFallback

warnings.filterwarnings("ignore", category=PWMSoftwareFallback)

Device.pin_factory = LGPIOFactory()  

SERVO_GPIO = 17  # GPIO17 = physical pin 11


class PulseServo:
    """Servo pulses with 1 us resolution via lgpio.tx_servo.

    gpiozero's Servo can't be used for this: its lgpio backend sends the duty cycle as a whole percent
    (int(value * 100)), and at 50 Hz 1 % = 200 us, so every pulse is snapped to 1000/1200/.../2000 us.
    """

    def __init__(self, gpio=SERVO_GPIO):
        import lgpio
        self._lg = lgpio
        self.gpio = gpio
        self.h = lgpio.gpiochip_open(Device.pin_factory._chip)   # same chip gpiozero picked (4 on a Pi 5)
        lgpio.gpio_claim_output(self.h, gpio, 0)
        self.us = None

    def set_us(self, us):
        us = int(round(min(2500, max(500, us))))
        if us != self.us:                  # each tx_servo call queues a change; only send real changes
            self._lg.tx_servo(self.h, self.gpio, us)
            self.us = us

    def close(self):
        try:
            self._lg.tx_servo(self.h, self.gpio, 0)   # stop pulses
            self._lg.gpio_free(self.h, self.gpio)
        finally:
            self._lg.gpiochip_close(self.h)


def run_servo(stop=None, seconds=5, speed=1.0, back_seconds=None, back_speed=None, neutral=0.0):
    """Continuous servo: forward `speed` for `seconds`, pause 1 s, reverse `back_speed` for `back_seconds`
    (both default to the forward values). Speed 0..1 maps to pulse width 1.5 ms (stop) .. 2.0 ms forward /
    1.0 ms reverse. `neutral` is the value that actually stops this servo (0 = 1.5 ms), used for the pauses.
    Values are gpiozero-style (-1..1 = 1000..2000 us) but sent as exact microseconds via PulseServo."""
    back_seconds = seconds if back_seconds is None else back_seconds
    back_speed = speed if back_speed is None else back_speed
    servo = PulseServo()

    def us(value):
        return 1500 + 500 * value

    """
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
    
    
    try:
      print("Hold Center")
      sleep(5)
      for angle in (-30, 0, 30, 0):
        print("angle:", angle)
        servo.angle = angle
        sleep(3)
    finally:
      servo.close()
    """
    
    def spin(value, label, secs):
        servo.set_us(us(value))
        print(f"{label}: {servo.us} us for {secs} s", flush=True)
        sleep(secs)

    try:
        spin(speed, "Forward", seconds)

        servo.set_us(us(neutral))
        print("Pause", flush=True)
        sleep(1)

        spin(-back_speed, "Reverse", back_seconds)

        servo.set_us(us(neutral))
        print("Stopped", flush=True)
        sleep(1)
    finally:
        servo.close()
    
    
