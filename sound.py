import subprocess
import random
import time

SOUNDS = [
	"/home/kachow/ece449/scream_2.wav",
	"/home/kachow/ece449/dog.wav",
]


_bag = []


def next_sound():
	"""Shuffle-bag pick: every sound plays once (random order) before any repeats, never twice in a row."""
	global _bag
	if not _bag:
		last = getattr(next_sound, "last", None)
		_bag = random.sample(SOUNDS, len(SOUNDS))
		if len(_bag) > 1 and _bag[-1] == last:      # we pop from the end, so don't start with the last one
			_bag[0], _bag[-1] = _bag[-1], _bag[0]
	next_sound.last = _bag.pop()
	return next_sound.last


def play_sound():
	"""Play one sound to the end (blocking)."""
	subprocess.run(["aplay", "-D", "plughw:2,0", next_sound()], check=True)


def play_sounds_for(seconds):
	"""Pick one sound and loop it for exactly `seconds`, cutting it off when time is up."""
	sound = next_sound()
	end = time.monotonic() + seconds
	while (left := end - time.monotonic()) > 0:
		p = subprocess.Popen(["aplay", "-q", "-D", "plughw:2,0", sound])
		try:
			p.wait(timeout=left)
		except subprocess.TimeoutExpired:
			p.terminate()
			p.wait()
	
	#/home/kachow/ece449/murder-scream-loud_C#_major.m4a is the original)
	#/usr/share/sounds/alsa/Front_Right.wav
