from picamzero import Camera
from time import sleep
import os

home_dir = os.environ['HOME']

cam = Camera()
cam.start_preview()
cam.take_photo(f"{home_dir}/Desktop/new_image.jpg")
sleep(5)
cam.stop_preview()

