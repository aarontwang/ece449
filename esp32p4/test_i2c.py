"""Which camera sensor is on the CSI connector, if any? Scans the camera's I2C (SCCB) bus.

    python esp32p4/deploy.py --run esp32p4/test_i2c.py

camera.init() is called first because it switches on the camera's power rails (LDO); it is
allowed to fail (e.g. 'CSI init failed'). Then the I2C bus is scanned and known sensor addresses
are named. Nothing found -> ribbon not seated / reversed, or the connector pins differ.
"""
import time

from machine import I2C, Pin

SENSORS = {0x36: "OV5647 (Pi Camera v1 / Arducam 5MP / SEN0173) - supported",
           0x1A: "IMX708 (Pi Camera Module 3) - NOT supported by this firmware",
           0x10: "IMX219 (Pi Camera Module v2) - NOT supported by this firmware",
           0x1A + 0x100: "", 0x30: "SC2336 - supported", 0x3C: "OV5640/OV2640 (DVP) ?"}
BUSES = ((8, 7), (7, 8))    # (scl, sda) candidates: board I2C is SDA 7 / SCL 8 per DFRobot's pin table

try:
    import camera
    print("camera.init() ...")
    camera.init()
    print("  init OK (sensor supported). You can run test_camera.py.")
except Exception as e:
    print("  camera.init() failed:", e, "(expected if the sensor is unsupported or absent)")
time.sleep_ms(200)

found_any = False
for scl, sda in BUSES:
    try:
        i2c = I2C(0, scl=Pin(scl), sda=Pin(sda), freq=100_000)
        addrs = i2c.scan()
    except Exception as e:
        print("I2C scl=%d sda=%d: %s" % (scl, sda, e))
        continue
    print("I2C scl=%d sda=%d: %s" % (scl, sda, [hex(a) for a in addrs] or "nothing"))
    for a in addrs:
        name = SENSORS.get(a)
        if name:
            print("   -> 0x%02x = %s" % (a, name))
            found_any = True
    if addrs:
        break

if not found_any:
    print("no known camera sensor answered. Check: ribbon fully in at BOTH ends, contacts toward the\n"
          "connector pins (blue tab toward the latch), camera in the CSI socket (not DSI), board power-cycled\n"
          "after plugging the camera in.")
