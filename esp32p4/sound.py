"""Play a WAV file through an I2S DAC / amplifier with machine.I2S.

The FireBeetle 2 ESP32-P4 kit has a PDM microphone but no documented speaker output, so the
scream goes out over I2S (standard Philips format, 16-bit): BCLK->GPIO 20, LRCLK->GPIO 21,
DOUT->GPIO 22.  Current board: PCM5102A stereo DAC (line level, so it needs powered speakers,
headphones or an amp after it).  PCM5102A breakout wiring besides the three I2S lines:
    VIN 3V3 (or 5 V), GND, SCK -> GND (use the internal PLL; no master clock from the ESP),
    FMT -> GND (I2S format), XSMT -> 3V3 (unmute), FLT and DEMP -> GND.
A MAX98357A amp works on the same three lines (BCLK/LRC/DIN).
The WAV must be PCM 16-bit; mono or stereo, 8-48 kHz. Convert with:
    ffmpeg -i scream.wav -ac 1 -ar 16000 -sample_fmt s16 scream16k.wav
"""
import struct
from machine import I2S, Pin

I2S_ID = 1          # I2S0 is used by the microphone example (PDM_RX)
SCK_PIN = 20        # BCLK  (check these against the IO expansion board labels; 23 is the PIR)
WS_PIN = 21         # LRCLK
SD_PIN = 22         # DOUT -> DIN of the DAC / amplifier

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


def play_wav(path, on_chunk=None):
    """Block until the file has played. Volume is set downstream (amp gain / powered speaker).
    on_chunk() is called after every CHUNK written, so the caller can step a servo / flash a light.
    """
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
                if on_chunk:
                    on_chunk()
            # let the DMA buffer drain before tearing the peripheral down
            i2s.write(bytearray(2000))
        finally:
            i2s.deinit()
