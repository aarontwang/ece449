"""Hardware smoke test: only the LED (and the PIR), nothing else. No camera, detector, servo or sound.

Run it on the board without touching main.py:
    python esp32p4/deploy.py --run esp32p4/test_led.py        (Ctrl-C to stop)

Phase 1: blinks the LED 5 times (proves LED_PIN is right).
Phase 2: LED follows the PIR: on while motion is reported, off otherwise, with a console line on
         each change. Leave PIR_PIN unwired and the LED should stay off (pull-down).
Same pins as main.py; change them here if you change them there.
"""
import time

from machine import Pin

LED_PIN = 3          # on-board LED of the FireBeetle 2 ESP32-P4 (main.py: LED_PIN)
PIR_PIN = 4          # PIR OUT (main.py: PIR_PIN)
BLINKS = 5

led = Pin(LED_PIN, Pin.OUT, value=0)
pir = Pin(PIR_PIN, Pin.IN, Pin.PULL_DOWN)

print("phase 1: blinking LED on GPIO %d %d times" % (LED_PIN, BLINKS))
for i in range(BLINKS):
    led.value(1)
    time.sleep_ms(300)
    led.value(0)
    time.sleep_ms(300)

print("phase 2: LED follows PIR on GPIO %d (Ctrl-C to stop)" % PIR_PIN)
last = None
while True:
    v = pir.value()
    if v != last:
        led.value(v)
        print("motion" if v else "no motion", "-> LED", "on" if v else "off")
        last = v
    time.sleep_ms(50)
