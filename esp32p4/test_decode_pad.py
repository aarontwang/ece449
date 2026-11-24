"""How much zero padding after EOI does the board's jpeg.Decoder need on frames it rejects, and
is the padded decode a correct picture?

Uses the frames test_idle.py left on the flash (/f_*_bad.jpg, /f_*_ok.jpg).  No camera needed.
Writes /dump_pad.jpg: the padded decode of the first bad frame, re-encoded, for viewing on the laptop.

    python esp32p4/deploy.py --run esp32p4/test_decode_pad.py
    python -m mpremote connect COM3 cp :dump_pad.jpg .
"""
import gc
import os

from jpeg import Decoder, Encoder

from imgutil import jpeg_dimensions

dec = Decoder()


def decodes(b):
    try:
        fb = dec.decode(b)
        del fb
        gc.collect()
        return True
    except Exception:
        gc.collect()
        return False


def min_pad(raw, hi=65536):
    """Smallest zero padding (bytes) that makes raw decode; None if even hi is not enough."""
    if decodes(raw):
        return 0
    if not decodes(raw + bytes(hi)):
        return None
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if decodes(raw + bytes(mid)):
            hi = mid
        else:
            lo = mid
    return hi


names = sorted(f for f in os.listdir("/") if f.startswith("f_") and f.endswith(".jpg"))
dumped = False
for name in names:
    raw = open("/" + name, "rb").read()
    pad = min_pad(raw)
    print("%-16s %6d bytes  min pad: %s" % (name, len(raw), pad))
    if pad and not dumped:
        w, h = jpeg_dimensions(raw)
        fb = dec.decode(raw + bytes(pad + 64))
        enc = Encoder(width=w, height=h, pixel_format="RGB888")
        with open("/dump_pad.jpg", "wb") as f:
            f.write(enc.encode(fb))
        print("   padded decode of %s re-encoded to /dump_pad.jpg" % name)
        del fb, enc
        dumped = True
    del raw
    gc.collect()
