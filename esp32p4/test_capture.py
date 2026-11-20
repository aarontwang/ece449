"""DFRobot's bare camera example, unchanged: init, wait 5 s, capture one JPEG, save it. Nothing else.

    python esp32p4/deploy.py --run esp32p4/test_capture.py
    python -m mpremote connect COM3 cp :capture.jpg .       # fetch the photo to the laptop
"""
import camera, time, jpeg

import esp
esp.osdebug(0, esp.LOG_DEBUG)

camera.init()
try:
    time.sleep(2)
    img = camera.capture()
    with open("capture.jpg", "wb") as f:
        f.write(img)
    print("saved", len(img), "bytes")
finally:
    camera.deinit()
