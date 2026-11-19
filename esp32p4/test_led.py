"""Hardware smoke test: only the LED (and the PIR), nothing else. No camera, detector, servo or sound.

Run it on the board without touching main.py:
    python esp32p4/deploy.py --run esp32p4/test_led.py        (Ctrl-C to stop)

Phase 1: blinks the LED 5 times (proves LED_PIN is right).
Phase 2: LED follows the PIR and the console shows the raw pin value with timing, so a sensor that
         is stuck high is easy to tell from one that is reporting real motion:
             t=  12.5s  pir=1  (high for 12.5s)   <- printed every 0.5 s while the value is 1,
             t=  40.0s  pir=0  (changed after 27.5s)      and on every change

What to expect from a common PIR module (HC-SR501 / Gravity PIR):
  * WARM-UP: for 30-60 s after power-up the output is high or flaps. Wait a minute before judging.
  * HOLD TIME: after a trigger the output stays high for the module's delay time, 2-5 s at the
    minimum pot setting but up to several MINUTES if the time-delay potentiometer is turned up.
    Turn it fully counter-clockwise (shortest) for testing.
  * REPEAT MODE: with the jumper on H (repeatable) the hold restarts on every bit of motion, so
    anyone moving near it keeps it high. Use L (single) while testing.
  * Stuck high forever even when covered -> wrong pin, or a 5 V-only module on 3.3 V, or OUT shorted.
    Stuck low forever -> no power, or OUT wired to a different GPIO than PIR_PIN.
Same pins as main.py; change them here if you change them there.
"""
import time

from machine import Pin

LED_PIN = 3          # on-board LED of the FireBeetle 2 ESP32-P4 (main.py: LED_PIN)
PIR_PIN = 4          # PIR OUT (main.py: PIR_PIN)
PIR_PULL = Pin.PULL_DOWN   # PIR modules drive the line both ways; set to None if yours is open-collector
BLINKS = 5

led = Pin(LED_PIN, Pin.OUT, value=0)
pir = Pin(PIR_PIN, Pin.IN, PIR_PULL)

print("phase 1: blinking LED on GPIO %d %d times" % (LED_PIN, BLINKS))
for i in range(BLINKS):
    led.value(1)
    time.sleep_ms(300)
    led.value(0)
    time.sleep_ms(300)

print("phase 2: LED follows PIR on GPIO %d (Ctrl-C to stop). Remember the 30-60 s warm-up." % PIR_PIN)
t0 = time.ticks_ms()
last = pir.value()
led.value(last)
t_change = t0
t_report = t0
print("t=%6.1fs  pir=%d  (initial)" % (0.0, last))
while True:
    now = time.ticks_ms()
    v = pir.value()
    if v != last:
        led.value(v)
        print("t=%6.1fs  pir=%d  (changed after %.1fs)  LED %s"
              % (time.ticks_diff(now, t0) / 1000, v, time.ticks_diff(now, t_change) / 1000, "on" if v else "off"))
        last = v
        t_change = now
        t_report = now
    elif v and time.ticks_diff(now, t_report) >= 500:
        held = time.ticks_diff(now, t_change) / 1000
        hint = "   <- warm-up or long hold time? see docstring" if held > 10 else ""
        print("t=%6.1fs  pir=1  (high for %.1fs)%s" % (time.ticks_diff(now, t0) / 1000, held, hint))
        t_report = now
    time.sleep_ms(20)
