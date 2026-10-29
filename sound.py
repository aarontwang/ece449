import subprocess
import random

def play_sound():
	
	sounds = [
	"/home/kachow/ece449/murder-scream-loud_C#_major.wav",
	"/usr/share/sounds/alsa/Front_Right.wav",
	]
	
	selected_sound = random.choice(sounds)
	
	subprocess.run(["aplay", "-D", "plughw:2,0", selected_sound], check=True)
	
	#/home/kachow/ece449/murder-scream-loud_C#_major.m4a is the original)
	#/usr/share/sounds/alsa/Front_Right.wav
