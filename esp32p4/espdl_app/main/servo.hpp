// Hobby servo on an LEDC PWM pin (port of ../servo.py). 50 Hz, 500-2500 us pulse = -90..+90 degrees.
#pragma once

namespace servo {
void init(int pin);
void angle(int deg);   // -90..+90; INVERT in servo.cpp mirrors it like the MicroPython version
void detach();         // stop the pulses (no holding torque, no buzz)
} // namespace servo
