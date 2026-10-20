from gpiozero import Device, MotionSensor, LED
#from gpiozero.pins.lgpio import LGPI0Factory
from signal import pause
from time import sleep

# Device.pin_factory = LGPI0Factory()
pir = MotionSensor(12)
led = LED(16)
led.off()

print("wait 15s")
sleep(15)
print("ready")
num = 0

while True:
    pir.wait_for_motion()
    # after motion sensed, stop PIR sensing for period of time
    print("Kachow")
    num = num + 1
    led.on()
    pir.wait_for_no_motion()
    led.off()
    print(num)
