"""External light only: blink LIGHT_PIN, nothing else (no camera, PIR, servo or sound).

    python esp32p4/deploy.py --run esp32p4/test_light.py

Announces each state so you can compare with what the light does.  The on-board LED (GPIO 3)
blinks in step as a reference.  Light never comes on -> wrong pin / no common ground / the light
needs more current than a GPIO gives (use a MOSFET or relay module).  Light inverted -> active-low
module: set LIGHT_ACTIVE_LOW = True here and in app.py.
"""
import time

from machine import Pin

LIGHT_PIN = 52          # app.py: LIGHT_PIN
LIGHT_ACTIVE_LOW = False
LED_PIN = 3
BLINKS = 8
PERIOD_S = 1.5

light = Pin(LIGHT_PIN, Pin.OUT)
led = Pin(LED_PIN, Pin.OUT)


def set_light(on):
    light.value((not on) if LIGHT_ACTIVE_LOW else bool(on))
    led.value(bool(on))


print("light on GPIO %d, %d blinks of %.1f s (Ctrl-C to stop)" % (LIGHT_PIN, BLINKS, PERIOD_S))
try:
    for k in range(1, BLINKS + 1):
        set_light(True)
        print("%d: light ON  (pin reads %d)" % (k, light.value()))
        time.sleep(PERIOD_S)
        set_light(False)
        print("%d: light OFF (pin reads %d)" % (k, light.value()))
        time.sleep(PERIOD_S)
finally:
    set_light(False)
    print("done, light off")
