"""Play a WAV file through an I2S amplifier (e.g. MAX98357A) with machine.I2S.

The FireBeetle 2 ESP32-P4 kit has a PDM microphone but no documented speaker output, so the
scream needs a small I2S amp board: VIN->3V3, GND->GND, BCLK->GPIO 21, LRC->GPIO 22, DIN->GPIO 23,
speaker on the amp's output. The WAV must be PCM 16-bit; mono or stereo, 8-48 kHz. Convert with:
    ffmpeg -i scream.wav -ac 1 -ar 16000 -sample_fmt s16 scream16k.wav
"""
import struct
from machine import I2S, Pin

I2S_ID = 1          # I2S0 is used by the microphone example (PDM_RX)
SCK_PIN = 21        # BCLK  (check these against the IO expansion board labels; 20 is the PIR)
WS_PIN = 22         # LRCLK
SD_PIN = 23         # DIN of the amplifier

CHUNK = 4096


def _parse_wav(f):
    """Return (channels, sample_rate, bits, data_offset, data_size) for a PCM WAV."""
    if f.read(4) != b"RIFF":
        raise ValueError("not a WAV")
    f.read(4)
    if f.read(4) != b"WAVE":
        raise ValueError("not a WAV")
    channels = rate = bits = None
    while True:
        hdr = f.read(8)
        if len(hdr) < 8:
            raise ValueError("no data chunk")
        cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
        if cid == b"fmt ":
            fmt = f.read(size)
            audio_format, channels, rate = struct.unpack("<HHI", fmt[:8])
            bits = struct.unpack("<H", fmt[14:16])[0]
            if audio_format != 1 or bits != 16:
                raise ValueError("need PCM 16-bit WAV (got format %d, %d bits)" % (audio_format, bits))
        elif cid == b"data":
            return channels, rate, bits, f.tell(), size
        else:
            f.read(size + (size & 1))


def play_wav(path):
    """Block until the file has played. Volume is set on the amplifier (MAX98357A gain pin)."""
    with open(path, "rb") as f:
        channels, rate, bits, offset, size = _parse_wav(f)
        f.seek(offset)
        i2s = I2S(
            I2S_ID,
            sck=Pin(SCK_PIN), ws=Pin(WS_PIN), sd=Pin(SD_PIN),
            mode=I2S.TX, bits=bits,
            format=I2S.STEREO if channels == 2 else I2S.MONO,
            rate=rate, ibuf=20000,
        )
        try:
            buf = bytearray(CHUNK)
            mv = memoryview(buf)
            remaining = size
            while remaining > 0:
                n = f.readinto(mv[:min(CHUNK, remaining)])
                if not n:
                    break
                i2s.write(mv[:n])
                remaining -= n
            # let the DMA buffer drain before tearing the peripheral down
            i2s.write(bytearray(2000))
        finally:
            i2s.deinit()
