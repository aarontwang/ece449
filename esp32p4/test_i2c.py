"""Which camera sensor is on the CSI connector, if any? Scans the camera's I2C (SCCB) bus.

    python esp32p4/deploy.py --run esp32p4/test_i2c.py

The CSI connector's I2C is SCL = GPIO 8, SDA = GPIO 7 (DFRobot's own ESP-IDF CSI example). The
script reports the idle level of both lines, scans before and after camera.init() (which switches
on the MIPI LDO and may enable the camera), with and without internal pull-ups, and names known
sensor addresses. Nothing found -> ribbon not seated / reversed, camera in the DSI socket, or the
camera's power-enable line is not asserted.
"""
import time

from machine import I2C, Pin

SCL, SDA = 8, 7
SENSORS = {0x36: "OV5647 (Pi Camera v1 / Arducam 5MP / SEN0173) - supported",
           0x1A: "IMX708 (Pi Camera Module 3) - NOT supported by this firmware",
           0x10: "IMX219 (Pi Camera Module v2) - NOT supported by this firmware",
           0x30: "SC2336 - supported",
           0x3C: "OV5640 / OV2640"}


def levels():
    a = Pin(SCL, Pin.IN).value()
    b = Pin(SDA, Pin.IN).value()
    note = "" if (a and b) else "   <- a line is low: bus held down or no pull-ups (idle should be 1/1)"
    print("  idle levels: SCL=%d SDA=%d%s" % (a, b, note))


def scan(label, pull=None):
    if pull is not None:
        Pin(SCL, Pin.IN, pull)
        Pin(SDA, Pin.IN, pull)
    try:
        addrs = I2C(0, scl=Pin(SCL), sda=Pin(SDA), freq=100_000).scan()
    except Exception as e:
        print("  scan %s: error %s" % (label, e))
        return []
    print("  scan %s: %s" % (label, [hex(x) for x in addrs] or "nothing"))
    for x in addrs:
        if x in SENSORS:
            print("     -> 0x%02x = %s" % (x, SENSORS[x]))
    return addrs


print("before camera.init():")
levels()
found = scan("no internal pull-ups")
found += scan("with internal pull-ups", Pin.PULL_UP)

try:
    import camera
    print("camera.init() ...")
    camera.init()
    print("  init OK (sensor supported). You can run test_camera.py.")
except Exception as e:
    print("  camera.init() failed:", e)
time.sleep_ms(300)

print("after camera.init():")
levels()
found += scan("no internal pull-ups")
found += scan("with internal pull-ups", Pin.PULL_UP)

if not any(a in SENSORS for a in found):
    print("no known camera sensor answered on SCL %d / SDA %d.\n"
          "  1. Power the board OFF. Re-seat the ribbon at BOTH ends: latch pulled out, cable pushed fully home,\n"
          "     silver contacts toward the connector's pins, blue tab toward the latch, latch pushed back in.\n"
          "  2. Camera must be in the CSI socket (the other identical socket is DSI, for a display).\n"
          "  3. Power ON and rerun. If still nothing, try the opposite cable orientation at the board end." % (SCL, SDA))
