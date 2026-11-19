"""Which GPIO is the PIR really on, and which pins are pulled high by the board itself?

    python esp32p4/deploy.py --run esp32p4/test_pins.py        (Ctrl-C to stop)

Configures a set of candidate GPIOs as inputs with the internal pull-down and prints a row of
their values once a second. Read it like this:
  * a pin that reads 1 all the time, even with the PIR's OUT wire unplugged -> that pin is pulled
    high on the board or wired to something else; do not use it for the PIR
  * a pin that is 0 and goes to 1 when you wave at the sensor (and back to 0 after its hold time)
    -> that is the PIR; put that number in PIR_PIN in main.py / test_led.py
  * all candidates 0 while you wave -> the OUT wire is on a pin that is not in CANDIDATES (add it),
    or the PIR has no power
Unplug / replug the OUT wire while it runs and watch which column changes.
"""
import time

from machine import Pin

# GPIOs with no assigned function in DFRobot's pin table for the FireBeetle 2 ESP32-P4.
# Deliberately NOT included: 3 LED, 6 C6 wake, 7/8 I2C, 9/12 mic, 14-19 Wi-Fi SDIO, 24/25 USB,
# 35 BOOT, 37/38 UART, 39-45 TF card, 54 C6 enable.
CANDIDATES = (0, 1, 2, 4, 5, 10, 11, 13, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31, 32, 33, 36,
              46, 47, 48, 49, 50, 51, 52, 53)

pins = {}
for n in CANDIDATES:
    try:
        pins[n] = Pin(n, Pin.IN, Pin.PULL_DOWN)
    except Exception as e:  # not a valid GPIO on this chip/build
        print("GPIO %d: %s" % (n, e))

order = sorted(pins)
print("reading %d pins with pull-down; 1 = high. Wave at the PIR, then unplug its OUT wire." % len(order))
print("      " + " ".join("%2d" % n for n in order))
prev = None
t0 = time.ticks_ms()
while True:
    vals = [pins[n].value() for n in order]
    row = " ".join(" %d" % v for v in vals)
    changed = "" if prev is None or vals == prev else "   <- changed: GPIO " + ",".join(
        str(n) for n, a, b in zip(order, prev, vals) if a != b)
    print("%5.1fs %s%s" % (time.ticks_diff(time.ticks_ms(), t0) / 1000, row, changed))
    prev = vals
    time.sleep(1)
