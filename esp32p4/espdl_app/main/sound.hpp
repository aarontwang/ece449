// WAV playback over I2S to a PCM5102A / MAX98357A (port of ../sound.py). PCM 16-bit, mono or stereo, 8-48 kHz.
#pragma once
#include <functional>

namespace sound {
// Blocks until the file has played. on_chunk() runs after every 4 KB written so the caller can step the
// servo / flip the light meanwhile (Sweep in app_main.cpp). Returns false if the file could not be played.
bool play_wav(const char *path, const std::function<void()> &on_chunk);
} // namespace sound
