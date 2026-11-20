"""Capture several frames and check them WITHOUT decoding on the board: size, JPEG start/end markers,
and whether consecutive frames differ. Saves them as /frame_N.jpg for inspection on the laptop.

    python esp32p4/deploy.py --run esp32p4/test_frames.py
    python -m mpremote connect COM3 cp :frame_1.jpg :frame_2.jpg :frame_3.jpg .

Reading the output:
  * all frames 'EOI ok', identical size, and 'same as previous'      -> constant image (lens covered / no data)
  * sizes vary, 'EOI ok'                                               -> live pictures; decode on the laptop
  * 'EOI MISSING' or 'JPEG decoding failed: Input data not enough'     -> capture() returned a truncated buffer:
    the frame is bigger than the firmware's JPEG buffer, or the buffer was overwritten; see the notes in README
"""
import time

import camera

from imgutil import jpeg_dimensions

N = 4
camera.init()
try:
    time.sleep(3)                         # let auto-exposure settle; do NOT hammer capture() meanwhile
    prev = None
    for k in range(1, N + 1):
        img = camera.capture()
        if not img:
            print("frame %d: capture() returned nothing" % k)
            time.sleep(1)
            continue
        b = bytes(img)                    # copy out of any driver-owned buffer immediately
        n = len(b)
        soi = b[0] == 0xFF and b[1] == 0xD8
        eoi = b[-2] == 0xFF and b[-1] == 0xD9
        try:
            dims = "%dx%d" % jpeg_dimensions(b)
        except Exception as e:
            dims = "no SOF (%s)" % e
        same = "same as previous" if prev is not None and b == prev else "differs"
        name = "/frame_%d.jpg" % k
        with open(name, "wb") as f:
            f.write(b)
        print("frame %d: %6d bytes  %s  SOI %s  EOI %s  %s  -> %s"
              % (k, n, dims, "ok" if soi else "MISSING", "ok" if eoi else "MISSING", same, name))
        prev = b
        del img
        time.sleep(1)
finally:
    camera.deinit()
    print("camera released")
