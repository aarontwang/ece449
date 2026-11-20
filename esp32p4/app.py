"""PIR-triggered camera for the FireBeetle 2 ESP32-P4 AI kit: scream + servo when a stuffed animal
(and no human) is in the photo. Port of ../pir_camera_animal.py to DFRobot's MicroPython firmware.

This is the application; the board's main.py imports it at boot unless a file named `dev` exists
(python esp32p4/deploy.py --dev). Reason: on this firmware only the FIRST camera.init() after a hard
reset delivers pictures; any later init() (after deinit, or after Ctrl-C) returns all-black frames.
So the app must own the one init per boot, and test scripts need an idle board (deploy.py --run
sets the dev flag and hard-resets before running).

Flow per PIR trigger (same as the Pi version):
    LED on -> camera.capture() -> jpeg decode -> espdl.CocoDetector -> rules.decide()
    -> stuffed_animal: servo sweeps while N_SOUNDS screams play, else stay quiet
    -> annotated JPEG saved to /sd/images/result_<time>_<label>_p<..>_a<..>.jpg
    -> COOLDOWN_S, wait for PIR to drop, LED off

Model: the firmware's built-in YOLO11n COCO detector (80 classes). Your custom raccoon/squirrel/
groundhog model cannot be loaded into it, so "stuffed animal" = COCO class 77 "teddy bear", and
"human" = class 0 "person". On the laptop a COCO yolov8s found a teddy bear >= 0.3 in 58/58 of the
indoor photos; the on-board YOLO11n is smaller, so expect to tune ANIMAL_THRESHOLD after a few runs.

The camera is released in a finally block: the ESP32-P4 has one CSI controller and a soft reset does
not free it, so without camera.deinit() any later camera.init() (e.g. mpremote run test_capture.py)
fails with "CSI init failed" until the board is hard-reset.
"""
import gc
import os
import random
import time

import camera
from espdl import CocoDetector
from jpeg import Decoder, Encoder
from machine import Pin, RTC, SDCard

import rules
from imgutil import draw_rectangle, jpeg_dimensions
from servo import Servo
from sound import play_wav

# ------------------------------------------------------------------ pins (check expansion board labels)
PIR_PIN = 20          # PIR OUT (3.3 V logic). NOT GPIO 4: it is the JTAG MTMS pad with a default pull-up and
                     # reads a constant 1. Also avoid 9/12/14-19 (Wi-Fi + mic), 39-45 (TF card), 24/25 (USB).
LED_PIN = 3          # on-board LED on the FireBeetle 2 ESP32-P4
SERVO_PIN = 10       # servo signal (servo power from 5 V, common GND)
# I2S amplifier pins (21/22/23) live in sound.py

# ------------------------------------------------------------------ behaviour (same as the Pi script)
HUMAN_THRESHOLD = 0.5    # min person-box score to count as a human present -> stay quiet
MIN_AREA = 0.01          # ignore person boxes under 1% of the frame (far-away pedestrians)
ANIMAL_THRESHOLD = 0.3   # min teddy-bear-box score for the scare
N_SOUNDS = 3
SOUND_DIRS = ("/sd/sounds", "/sounds")   # 16-bit WAVs; TF card folder first, then the board flash
                                         # (filled by: python esp32p4/deploy.py --sounds <wav files>)
COOLDOWN_S = 5
SAVE_DIR_SD = "/sd/images"      # used when a TF card is present
SAVE_DIR_FLASH = "/images"      # fallback on the board's own flash ...
MAX_FLASH_IMAGES = 20            # ... keeping only the newest N (a 640x480 JPEG is ~60-100 KB)
MIN_FREE_KB = 300                # stop saving to flash below this much free space

# ------------------------------------------------------------------ setup
pir = Pin(PIR_PIN, Pin.IN, Pin.PULL_DOWN)
led = Pin(LED_PIN, Pin.OUT, value=0)
servo = Servo(SERVO_PIN)
servo.detach()

# TF card is optional: without one, photos go to the flash and sounds come from /sounds
try:
    sd = SDCard(slot=0, width=4, sck=43, cmd=44, data=(39, 40, 41, 42))
    os.mount(sd, "/sd")
    SAVE_DIR = SAVE_DIR_SD
    print("TF card mounted at /sd")
except Exception as e:
    SAVE_DIR = SAVE_DIR_FLASH
    print("no TF card (%s); saving up to %d photos in %s on the flash" % (e, MAX_FLASH_IMAGES, SAVE_DIR))
try:
    os.mkdir(SAVE_DIR)
except OSError:
    pass  # exists

rtc = RTC()

# Set once the camera is up (see the try block at the bottom); the functions below read them at call time.
WIDTH = HEIGHT = 0
decoder = encoder = detector = None


def find_sounds():
    files = []
    for d in SOUND_DIRS:
        try:
            files += [d + "/" + f for f in os.listdir(d) if f.lower().endswith(".wav")]
        except OSError:
            pass  # folder not there
    return files


SOUNDS = find_sounds()
print("human>=%.2f (area>=%.2f)  animal>=%.2f  sounds=%d x %d files %s"
      % (HUMAN_THRESHOLD, MIN_AREA, ANIMAL_THRESHOLD, N_SOUNDS, len(SOUNDS), SOUNDS))
if not SOUNDS:
    print("WARNING: no .wav found in %s; the scare will be servo-only" % (SOUND_DIRS,))


def timestamp():
    y, mo, d, _wd, h, mi, s, _us = rtc.datetime()
    return "%04d%02d%02d_%02d%02d%02d" % (y, mo, d, h, mi, s)


def wait_for(pin, level):
    while pin.value() != level:
        time.sleep_ms(50)


def scare():
    """Servo sweeps in the background (Timer) while the sounds play in the foreground."""
    servo.start_sweep(positions=(-90, 0, 90), step_ms=1000)
    try:
        if not SOUNDS:
            time.sleep(3)
        for _ in range(N_SOUNDS):
            play_wav(random.choice(SOUNDS))   # like the Pi's sound.py: a random clip each time
    except Exception as e:            # bad WAV / no amp wired: still finish the sweep
        print("sound failed:", e)
        time.sleep(3)
    finally:
        servo.stop()
        servo.angle(0)
        time.sleep_ms(500)
        servo.detach()


def free_kb(path):
    st = os.statvfs(path)
    return st[0] * st[3] // 1024


def prune_flash_images():
    """Keep only the newest MAX_FLASH_IMAGES-1 files so the next save fits (names sort by time)."""
    names = sorted(f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg"))
    for f in names[: max(0, len(names) - (MAX_FLASH_IMAGES - 1))]:
        os.remove(SAVE_DIR + "/" + f)


def save_annotated(framebuffer, results, label, person, plush):
    if SAVE_DIR == SAVE_DIR_FLASH:
        prune_flash_images()
        if free_kb("/") < MIN_FREE_KB:
            return "(skipped: only %d KB free on flash)" % free_kb("/")
    for r in results:
        color = (0, 0, 255) if r["category"] == rules.PERSON else (255, 0, 0)
        x1, y1, x2, y2 = r["box"]
        draw_rectangle(framebuffer, WIDTH, HEIGHT, x1, y1, x2, y2, color)
    name = "%s/result_%s_%s_p%.2f_a%.2f.jpg" % (SAVE_DIR, timestamp(), label, person, plush)
    with open(name, "wb") as f:
        f.write(encoder.encode(framebuffer))
    return name


# ------------------------------------------------------------------ camera + main loop
# Everything from camera.init() on is inside try/finally so that Ctrl-C (mpremote) or any error
# releases the CSI controller.
camera.init()
try:
    time.sleep(2)                       # sensor auto-exposure settles
    probe = camera.capture()
    WIDTH, HEIGHT = jpeg_dimensions(probe)
    print("camera frame %dx%d" % (WIDTH, HEIGHT))
    del probe

    decoder = Decoder()
    encoder = Encoder(width=WIDTH, height=HEIGHT, pixel_format="RGB888")
    detector = CocoDetector(width=WIDTH, height=HEIGHT)

    print("wait 5s")
    time.sleep(5)
    print("ready")

    while True:
        wait_for(pir, 1)
        print("motion")
        led.value(1)

        t0 = time.ticks_ms()
        img = camera.capture()
        framebuffer = bytearray(decoder.decode(img))
        del img
        results = detector.run(framebuffer) or []   # None when nothing is found
        label, person, plush = rules.decide(results, WIDTH, HEIGHT, HUMAN_THRESHOLD, MIN_AREA, ANIMAL_THRESHOLD)
        print("%s  (person %.2f, plush %.2f, %d boxes, %d ms)"
              % (label, person, plush, len(results), time.ticks_diff(time.ticks_ms(), t0)))

        if label == "stuffed_animal":
            print("Kachow")
            scare()
        else:
            print("staying quiet")

        try:
            print("saved", save_annotated(framebuffer, results, label, person, plush))
        except Exception as e:
            print("save failed:", e)
        del framebuffer, results
        gc.collect()

        time.sleep(COOLDOWN_S)           # ignore the PIR for a while after a trigger
        wait_for(pir, 0)
        led.value(0)
        print("motion stopped")
finally:
    camera.deinit()
    led.value(0)
    servo.detach()
    print("camera released")
