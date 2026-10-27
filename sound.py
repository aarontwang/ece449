import subprocess

def play_sound():
	subprocess.run([
	"aplay", "-D", "plughw:2,0", 
	"/usr/share/sounds/alsa/Front_Right.wav"], check=True)
