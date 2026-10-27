import subprocess

def play_sound():
	subprocess.run([
	"aplay", "-D", "plughw:2,0", 
	"/home/kachow/ece449/murder-scream-loud_C#_major.m4a"], check=True)
	#/home/kachow/ece449/murder-scream-loud_C#_major.m4a
	#if the above file doesnt work, revert back to 
	#/usr/share/sounds/alsa/Front_Right.wav
