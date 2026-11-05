from gpiozero import Device, AngularServo, Servo
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import warnings
from gpiozero.exc import PWMSoftwareFallback

warnings.filterwarnings("ignore", category=PWMSoftwareFallback)

Device.pin_factory = LGPIOFactory()  


def run_servo(stop=None, seconds=5):
    """Sweep -90 -> 0 -> 90. With a threading.Event `stop`, keep sweeping until it is set."""
    # BCM GPIO18 = physical pin 12
    servo = Servo(
        17,  # GPIO17 = physical pin 11
        initial_value=None,
        min_pulse_width=0.001,
        max_pulse_width=0.002,
    )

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
    
    neutral = 0  # Adjust slightly if it creeps when stopped
    speed = 0.7  # 0 to 1; increase for faster rotation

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
    
    
