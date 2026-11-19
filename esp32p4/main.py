"""PIR-triggered camera for the FireBeetle 2 ESP32-P4 AI kit: scream + servo when a stuffed animal
(and no human) is in the photo. Port of ../pir_camera_animal.py to DFRobot's MicroPython firmware.

Flow per PIR trigger (same as the Pi version):
    LED on -> camera.capture() -> jpeg decode -> espdl.CocoDetector -> rules.decide()
    -> stuffed_animal: servo sweeps while N_SOUNDS screams play, else stay quiet
    -> annotated JPEG saved to /sd/images/result_<time>_<label>_p<..>_a<..>.jpg
    -> COOLDOWN_S, wait for PIR to drop, LED off

Model: the firmware's built-in YOLO11n COCO detector (80 classes). Your custom raccoon/squirrel/
groundhog model cannot be loaded into it, so "stuffed animal" = COCO class 77 "teddy bear", and
"human" = class 0 "person". On the laptop a COCO yolov8s found a teddy bear >= 0.3 in 58/58 of the
indoor photos; the on-board YOLO11n is smaller, so expect to tune ANIMAL_THRESHOLD after a few runs.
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
PIR_PIN = 5          # PIR OUT (3.3 V logic). NOT GPIO 4: it is the JTAG MTMS pad with a default pull-up and
                     # reads a constant 1. Also avoid 9/12/14-19 (Wi-Fi + mic), 39-45 (TF card), 24/25 (USB).
LED_PIN = 3          # on-board LED on the FireBeetle 2 ESP32-P4
SERVO_PIN = 5        # servo signal (servo power from 5 V, common GND)
# I2S amplifier pins live in sound.py

# ------------------------------------------------------------------ behaviour (same as the Pi script)
HUMAN_THRESHOLD = 0.5    # min person-box score to count as a human present -> stay quiet
MIN_AREA = 0.01          # ignore person boxes under 1% of the frame (far-away pedestrians)
ANIMAL_THRESHOLD = 0.3   # min teddy-bear-box score for the scare
N_SOUNDS = 3
SOUND_DIRS = ("/sd/sounds", "/sounds")   # 16-bit WAVs; TF card folder first, then the board flash
                                         # (filled by: python esp32p4/deploy.py --sounds <wav files>)
COOLDOWN_S = 5
SAVE_DIR = "/sd/images"

# ------------------------------------------------------------------ setup
pir = Pin(PIR_PIN, Pin.IN, Pin.PULL_DOWN)
led = Pin(LED_PIN, Pin.OUT, value=0)
servo = Servo(SERVO_PIN)
servo.detach()

sd = SDCard(slot=0, width=4, sck=43, cmd=44, data=(39, 40, 41, 42))
os.mount(sd, "/sd")
try:
    os.mkdir(SAVE_DIR)
except OSError:
    pass  # exists

camera.init()
time.sleep(2)                       # sensor auto-exposure settles
probe = camera.capture()
WIDTH, HEIGHT = jpeg_dimensions(probe)
print("camera frame %dx%d" % (WIDTH, HEIGHT))
del probe

decoder = Decoder()
encoder = Encoder(width=WIDTH, height=HEIGHT, pixel_format="RGB888")
detector = CocoDetector(width=WIDTH, height=HEIGHT)
rtc = RTC()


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


def save_annotated(framebuffer, results, label, person, plush):
    for r in results:
        color = (0, 0, 255) if r["category"] == rules.PERSON else (255, 0, 0)
        x1, y1, x2, y2 = r["box"]
        draw_rectangle(framebuffer, WIDTH, HEIGHT, x1, y1, x2, y2, color)
    name = "%s/result_%s_%s_p%.2f_a%.2f.jpg" % (SAVE_DIR, timestamp(), label, person, plush)
    with open(name, "wb") as f:
        f.write(encoder.encode(framebuffer))
    return name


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
    results = detector.run(framebuffer)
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
