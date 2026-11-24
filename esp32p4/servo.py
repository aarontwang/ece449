"""Hobby servo on an ESP32-P4 LEDC PWM pin, with a background sweep driven by a hardware Timer.

The Pi version sweeps the servo in a thread while the sound plays. MicroPython's _thread is not
guaranteed on every build, so the sweep is stepped from a machine.Timer callback instead: start()
returns immediately, the servo keeps moving while the main loop plays audio, stop() ends it.
"""
from machine import Pin, PWM, Timer

INVERT = True       # True mirrors every angle (+90 <-> -90): flip this if the bird swings the wrong way


class Servo:
    def __init__(self, pin, freq=50, min_us=500, max_us=2500, min_angle=-90, max_angle=90):
        self.pwm = PWM(Pin(pin), freq=freq)
        self.period_us = 1_000_000 // freq
        self.min_us, self.max_us = min_us, max_us
        self.min_angle, self.max_angle = min_angle, max_angle
        self.timer = None
        self._positions = ()
        self._on_tick = None
        self._active = False
        self._i = 0

    def angle(self, deg):
        if INVERT:
            deg = -deg
        deg = max(self.min_angle, min(self.max_angle, deg))
        span = self.max_angle - self.min_angle
        us = self.min_us + (deg - self.min_angle) * (self.max_us - self.min_us) / span
        self.pwm.duty_u16(int(us * 65535 / self.period_us))

    def start_sweep(self, positions=(-90, 0, 90), step_ms=1000, timer_id=0, on_tick=None):
        """Move through `positions` every step_ms, repeating, until stop() is called.
        `on_tick()` is called on every step too (the app flashes the light with it)."""
        self.stop()
        self._positions = positions
        self._i = 0
        self._on_tick = on_tick
        self._active = True
        self.angle(positions[0])
        self.timer = Timer(timer_id)
        self.timer.init(period=step_ms, mode=Timer.PERIODIC, callback=self._tick)

    def _tick(self, _t):
        if not self._active:              # a tick queued before stop() must not move the servo afterwards
            return
        self._i = (self._i + 1) % len(self._positions)
        self.angle(self._positions[self._i])
        if self._on_tick:
            self._on_tick()

    def stop(self):
        self._active = False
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
