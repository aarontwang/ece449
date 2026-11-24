"""The whole app -- PIR, camera, detector, light, servo, sound, saved photo -- but the scare runs on
EVERY motion trigger, whatever the detector decided.  For checking the hardware end to end without
needing the plush in frame.

    python esp32p4/deploy.py --run esp32p4/test_always_scare.py        (Ctrl-C to stop)

The detector still runs and the log / photo name still show the real label and scores, so you can
see what it would have decided.  Afterwards `deploy.py --standalone` puts the normal app back.
"""
import sys


class testflags:                    # stands in for a module: app.py does `from testflags import SCARE_ALWAYS`
    SCARE_ALWAYS = True


sys.modules["testflags"] = testflags
import app  # noqa: E402,F401   runs the app's main loop until Ctrl-C
