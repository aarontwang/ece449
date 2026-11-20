"""DFRobot's bare camera example, unchanged: init, wait 5 s, capture one JPEG, save it. Nothing else.

    python esp32p4/deploy.py --run esp32p4/test_capture.py
    python -m mpremote connect COM3 cp :capture.jpg .       # fetch the photo to the laptop
"""
import camera, time, jpeg

camera.init()
time.sleep(5)            # let exposure settle
img = camera.capture()   # returns image data as bytes
camera.deinit()

with open("capture.jpg", "wb") as f:
    f.write(img)
print("saved capture.jpg (%d bytes)" % len(img))
