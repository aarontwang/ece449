"""Servo only: no camera, PIR, light or sound.

    python esp32p4/deploy.py --run esp32p4/test_servo.py

1. Centre, then step to +90 / 0 / -90 / 0 with a pause at each, announcing every move.
   Set DIRECTION = -1 at the top to mirror every move (e.g. to wind the bird back the other way).
2. The same background sweep the app uses while a scream plays (servo.start_sweep via a hardware
   Timer), for SWEEP_S seconds while the main loop keeps printing -- proves the Timer-driven sweep
   runs independently of the main loop.
3. Detach (no pulses), so the servo goes limp instead of buzzing.

Servo does nothing -> check it has 5 V (not 3.3 V), a ground shared with the board, and that the
signal wire is on GPIO SERVO_PIN.  Moves but hits the end stops -> narrow min_us / max_us in
servo.py (common values 500-2500 or 1000-2000 us).
"""
import time

from servo import Servo

SERVO_PIN = 50          # app.py: SERVO_PIN
DIRECTION = 1           # 1 = as written below, -1 = every move mirrored (run it the other way to unwind the bird)
HOLD_S = 1.5
SWEEP_S = 8

servo = Servo(SERVO_PIN)
print("servo on GPIO %d (50 Hz, %d-%d us pulses), DIRECTION %+d" % (SERVO_PIN, servo.min_us, servo.max_us, DIRECTION))
try:
    print("1. stepping")
    for deg in (0, 90, 0, -90, 0):
        deg *= DIRECTION
        servo.angle(deg)
        print("   angle %+d" % deg)
        time.sleep(HOLD_S)

    sweep = tuple(DIRECTION * p for p in (90, 0, -90))
    print("2. background sweep %+d / %+d / %+d every 1 s for %d s" % (sweep + (SWEEP_S,)))
    servo.start_sweep(positions=sweep, step_ms=1000)
    for k in range(SWEEP_S):
        time.sleep(1)
        print("   main loop still running, %d s" % (k + 1))
    servo.stop()
    servo.angle(0)
    time.sleep_ms(500)
finally:
    servo.detach()
    print("3. detached (no pulses). done")
