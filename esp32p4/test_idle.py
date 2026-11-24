"""Reproduce the 'first frame after idle fails to decode' problem without a PIR.

    python esp32p4/deploy.py --run esp32p4/test_idle.py

init -> probe -> sit idle for IDLE_S (like the app waiting on the PIR) -> capture+decode N times in a
row, logging length / markers / decode result / timing.  Every frame is saved as /f_<idle>_<k>_<ok|bad>.jpg so good and
bad ones can be pulled and compared on the laptop:

    python -m mpremote connect COM3 cp :f_40_1_bad.jpg .
"""
import gc
import time

import camera
from espdl import CocoDetector
from jpeg import Decoder, Encoder

from imgutil import jpeg_dimensions

IDLE_S = 3
N = 8
GAP_MS = 300
DECODE_PAD = 16384     # zero bytes appended after EOI before decoding (0 = reproduce the bug)
LIKE_APP = True        # load Encoder + CocoDetector first, skip the probe decode, run the detector per frame


def check(b):
    n = len(b)
    soi = n > 2 and b[0] == 0xFF and b[1] == 0xD8
    eoi = n > 2 and b[-2] == 0xFF and b[-1] == 0xD9
    return "%6d bytes SOI %s EOI %s" % (n, "ok" if soi else "MISSING", "ok" if eoi else "MISSING")


camera.init()
try:
    time.sleep(2)
    probe = bytes(camera.capture())
    w, h = jpeg_dimensions(probe)
    print("probe: %s  %dx%d" % (check(probe), w, h))
    dec = Decoder()
    det = enc = None
    if LIKE_APP:
        enc = Encoder(width=w, height=h, pixel_format="RGB888")
        det = CocoDetector(width=w, height=h)
        print("encoder + detector loaded, mem %d" % gc.mem_free())
    else:
        t = time.ticks_ms()
        fb = dec.decode(probe)
        print("probe decode ok: %d bytes in %d ms" % (len(fb), time.ticks_diff(time.ticks_ms(), t)))
        del fb
    del probe
    gc.collect()

    for idle in (IDLE_S, 3):
        print("idle %ds ..." % idle)
        time.sleep(idle)
        bad = 0
        for k in range(1, N + 1):
            t = time.ticks_ms()
            img = camera.capture()
            b = bytes(img) if img else b""
            del img
            t_cap = time.ticks_diff(time.ticks_ms(), t)
            try:
                fb = bytearray(dec.decode(b + bytes(DECODE_PAD) if DECODE_PAD else b))
                res = "decode ok (%d bytes)" % len(fb)
                if det is not None:
                    t2 = time.ticks_ms()
                    r = det.run(fb) or []
                    res += " det %d boxes %d ms" % (len(r), time.ticks_diff(time.ticks_ms(), t2))
                del fb
                name = "/f_%d_%d_ok.jpg" % (idle, k)
            except Exception as e:
                res = "DECODE FAILED: %s" % e
                bad += 1
                for again in range(1, 4):        # same bytes again: transient fault or bad data?
                    time.sleep_ms(100)
                    try:
                        fb = dec.decode(b)
                        res += " | retry %d on SAME bytes: ok" % again
                        del fb
                        break
                    except Exception as e2:
                        res += " | retry %d: fail" % again
                else:
                    try:                            # last resort: a fresh Decoder object
                        fb = Decoder().decode(b)
                        res += " | new Decoder(): ok"
                        del fb
                    except Exception as e3:
                        res += " | new Decoder(): fail (%s)" % e3
                name = "/f_%d_%d_bad.jpg" % (idle, k)
            with open(name, "wb") as f:      # keep every frame so good and bad can be compared
                f.write(b)
            res += " -> " + name
            print("  %d: %s  cap %4d ms  mem %7d  %s" % (k, check(b), t_cap, gc.mem_free(), res))
            del b
            gc.collect()
            time.sleep_ms(GAP_MS)
        print("idle %ds: %d/%d failed" % (idle, bad, N))
finally:
    camera.deinit()
    print("camera released")
