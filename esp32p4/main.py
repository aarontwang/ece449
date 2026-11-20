"""Boot stub. Starts the application (app.py) unless a file named `dev` exists on the board.

Why: on DFRobot's ESP32-P4 MicroPython firmware only the FIRST camera.init() after a hard reset
delivers pictures; a second init() in the same boot returns all-black frames. So whichever script
needs the camera must be the first one to run after reset. With the `dev` flag the board boots
idle and a test script run from the laptop gets that first init; without it, app.py does.

    python esp32p4/deploy.py --dev          # create the flag + reset: board boots idle (development)
    python esp32p4/deploy.py --standalone   # remove the flag + reset: app.py runs at boot (deployment)
"""
import os

if "dev" in os.listdir("/"):
    print("dev flag present: not starting app.py (deploy.py --standalone to enable it)")
else:
    import app  # noqa: F401
