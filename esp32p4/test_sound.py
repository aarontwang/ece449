"""Sound only: no camera, PIR or servo.

    python esp32p4/deploy.py --run esp32p4/test_sound.py

1. A 2 s 440 Hz tone generated on the board (proves the I2S wiring / DAC without needing any file).
2. Every WAV in /sd/sounds or /sounds, one after another, through the same play_wav() the app uses.

Silence on step 1 with no error = wiring / DAC pads: on a PCM5102A check XSMT -> 3V3 (unmute),
SCK -> GND, FMT -> GND, and that something amplified is on the DAC's line-level output.
"""
import math
import os
import struct
import time

from machine import I2S, Pin

from sound import I2S_ID, SCK_PIN, SD_PIN, WS_PIN, play_wav

TONE_HZ = 440
TONE_S = 2
RATE = 16000


def tone():
    print("1. %d Hz tone for %d s on BCLK %d / LRCLK %d / DOUT %d" % (TONE_HZ, TONE_S, SCK_PIN, WS_PIN, SD_PIN))
    i2s = I2S(I2S_ID, sck=Pin(SCK_PIN), ws=Pin(WS_PIN), sd=Pin(SD_PIN),
              mode=I2S.TX, bits=16, format=I2S.STEREO, rate=RATE, ibuf=20000)
    try:
        n = RATE // TONE_HZ * 10                       # whole cycles so the loop point is seamless
        cycle = bytearray(n * 4)
        for k in range(n):
            v = int(12000 * math.sin(2 * math.pi * TONE_HZ * k / RATE))
            struct.pack_into("<hh", cycle, k * 4, v, v)   # same sample on left and right
        t_end = time.ticks_add(time.ticks_ms(), TONE_S * 1000)
        while time.ticks_diff(t_end, time.ticks_ms()) > 0:
            i2s.write(cycle)
        i2s.write(bytearray(2000))
    finally:
        i2s.deinit()
    print("   tone done")


def wavs():
    for d in ("/sd/sounds", "/sounds"):
        try:
            names = sorted(f for f in os.listdir(d) if f.lower().endswith(".wav"))
        except OSError:
            continue
        if names:
            print("2. %d WAV file(s) in %s" % (len(names), d))
            for f in names:
                print("   playing", f)
                t = time.ticks_ms()
                play_wav(d + "/" + f)
                print("   done in %d ms" % time.ticks_diff(time.ticks_ms(), t))
                time.sleep_ms(500)
            return
    print("2. no WAV files on the board (deploy.py --sounds to upload them)")


tone()
time.sleep_ms(500)
wavs()
