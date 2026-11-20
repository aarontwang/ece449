"""Camera + detector smoke test: one capture, one detection, one saved photo. No PIR, servo or sound.

    python esp32p4/deploy.py --run esp32p4/test_camera.py
    python -m mpremote connect COM3 cp :capture.jpg .        # fetch the photo afterwards

Prints the JPEG size and frame dimensions (what main.py will use for the detector), the time of
one CocoDetector pass and the boxes it found, and writes /capture.jpg on the board's flash.
"""
import time

import camera
from espdl import CocoDetector
from jpeg import Decoder

from imgutil import jpeg_dimensions

COCO = {0: "person", 15: "cat", 16: "dog", 77: "teddy bear"}

print("camera.init() ...")
t0 = time.ticks_ms()
camera.init()
print("  ok in %d ms; waiting 2 s for exposure" % time.ticks_diff(time.ticks_ms(), t0))
time.sleep(2)

t0 = time.ticks_ms()
img = camera.capture()
dt = time.ticks_diff(time.ticks_ms(), t0)
if not img:
    raise SystemExit("capture() returned nothing: check the ribbon (contacts toward the connector pins, fully seated)")
w, h = jpeg_dimensions(img)
print("capture: %d bytes, %dx%d, %d ms" % (len(img), w, h, dt))
with open("/capture.jpg", "wb") as f:
    f.write(img)
print("saved /capture.jpg")

t0 = time.ticks_ms()
fb = bytearray(Decoder().decode(img))
print("decode: %d ms (%d bytes RGB888)" % (time.ticks_diff(time.ticks_ms(), t0), len(fb)))

t0 = time.ticks_ms()
det = CocoDetector(width=w, height=h)
print("detector built in %d ms" % time.ticks_diff(time.ticks_ms(), t0))
t0 = time.ticks_ms()
results = det.run(fb) or []       # the firmware returns None when nothing is found
print("detect: %d ms, %d boxes" % (time.ticks_diff(time.ticks_ms(), t0), len(results)))
for r in results:
    print("  %-12s %.2f  box %s" % (COCO.get(r["category"], "class %d" % r["category"]), r["score"], r["box"]))

camera.deinit()
print("done")
