import subprocess

def play_sound():
	subprocess.run([
	"aplay", "-D", "plughw:2,0", 
	"/home/kachow/ece449/murder-scream-loud_C#_major.wav"], check=True)
	#/home/kachow/ece449/murder-scream-loud_C#_major.m4a is the original)
	#/home/kachow/ece449/murder-scream-loud_C#_major.wav is the modified wav
	#if the above file doesnt work,ie the wav, revert back to 
	#/usr/share/sounds/alsa/Front_Right.wav
