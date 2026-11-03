"""Hobby servo on an ESP32-P4 LEDC PWM pin, with a background sweep driven by a hardware Timer.

The Pi version sweeps the servo in a thread while the sound plays. MicroPython's _thread is not
guaranteed on every build, so the sweep is stepped from a machine.Timer callback instead: start()
returns immediately, the servo keeps moving while the main loop plays audio, stop() ends it.
"""
from machine import Pin, PWM, Timer


class Servo:
    def __init__(self, pin, freq=50, min_us=500, max_us=2500, min_angle=-90, max_angle=90):
        self.pwm = PWM(Pin(pin), freq=freq)
        self.period_us = 1_000_000 // freq
        self.min_us, self.max_us = min_us, max_us
        self.min_angle, self.max_angle = min_angle, max_angle
        self.timer = None
        self._positions = ()
        self._i = 0

    def angle(self, deg):
        deg = max(self.min_angle, min(self.max_angle, deg))
        span = self.max_angle - self.min_angle
        us = self.min_us + (deg - self.min_angle) * (self.max_us - self.min_us) / span
        self.pwm.duty_u16(int(us * 65535 / self.period_us))

    def start_sweep(self, positions=(-90, 0, 90), step_ms=1000, timer_id=0):
        """Move through `positions` every step_ms, repeating, until stop() is called."""
        self.stop()
        self._positions = positions
        self._i = 0
        self.angle(positions[0])
        self.timer = Timer(timer_id)
        self.timer.init(period=step_ms, mode=Timer.PERIODIC, callback=self._tick)

    def _tick(self, _t):
        self._i = (self._i + 1) % len(self._positions)
        self.angle(self._positions[self._i])

    def stop(self):
        if self.timer is not None:
            self.timer.deinit()
            self.timer = None

    def detach(self):
        """Stop driving the servo (no pulses = no holding torque, no jitter)."""
        self.stop()
        self.pwm.duty_u16(0)

    def deinit(self):
        self.detach()
        self.pwm.deinit()
