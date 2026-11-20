"""Capture several frames over ~12 s and report how bright each one is. No PIR, servo, sound or detector.

    python esp32p4/deploy.py --run esp32p4/test_frames.py
    python -m mpremote connect COM3 cp :frame_12s.jpg .      # fetch one to look at

A frame that is ALL zeros (reported as 'max 0') means the sensor delivered no pixel data or the
lens is completely covered: remove the Arducam lens cap / protective film, point the camera at a
lit scene, and check the ribbon's data lanes (I2C can work while the MIPI lanes do not).
A dark-but-noisy frame ('max' > 0, low mean) is just under-exposed and improves with time.
"""
import time

import camera
from jpeg import Decoder

from imgutil import jpeg_dimensions

camera.init()
decoder = Decoder()
try:
    t0 = time.ticks_ms()
    for wait_s in (2, 5, 8, 12):
        while time.ticks_diff(time.ticks_ms(), t0) < wait_s * 1000:
            camera.capture()             # keep the pipeline flowing so auto-exposure can adapt
            time.sleep_ms(200)
        img = camera.capture()
        w, h = jpeg_dimensions(img)
        fb = decoder.decode(img)
        # brightness from a stride sample of the RGB888 buffer (fast enough in MicroPython)
        n = len(fb)
        step = max(1, n // 20000)
        total = mx = 0
        cnt = 0
        for i in range(0, n, step):
            v = fb[i]
            total += v
            cnt += 1
            if v > mx:
                mx = v
        name = "/frame_%ds.jpg" % wait_s
        with open(name, "wb") as f:
            f.write(img)
        print("t=%2ds  %dx%d  %6d bytes  mean %5.1f  max %3d  -> %s%s"
              % (wait_s, w, h, len(img), total / cnt, mx, name, "   <- ALL ZERO" if mx == 0 else ""))
        del fb, img
finally:
    camera.deinit()
    print("camera released")
