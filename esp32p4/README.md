# ESP32-P4 port of `pir_camera_animal.py`

Same behaviour as the Raspberry Pi script, on the **DFRobot FireBeetle 2 ESP32-P4 AI Development
Kit** (DFR1237) running DFRobot's MicroPython firmware: PIR motion -> photo -> detector ->
scream + servo when a stuffed animal is in frame and no human is, annotated photo to the TF card.

| | Raspberry Pi 5 (`../pir_camera_animal.py`) | ESP32-P4 (this folder) |
|---|---|---|
| runtime | Python + ultralytics + NCNN | MicroPython (DFRobot firmware) + built-in ESP-DL |
| model | YOLO-World, prompts `person` / `stuffed animal` | firmware's YOLO11n COCO detector (80 classes) |
| "stuffed animal" | prompt `stuffed animal` | COCO class 77 `teddy bear` |
| "human" | prompt `person` | COCO class 0 `person` |
| custom raccoon/squirrel/groundhog model | possible (NCNN export) | **not loadable** into this firmware |
| sound | `aplay` to USB/HDMI audio | WAV over I2S to an amplifier board (none on the kit) |
| servo while sound plays | thread | hardware `Timer` callback |

Rule (unchanged, `rules.py`): a `person` box scoring >= 0.5 and covering >= 1 % of the frame means a
human is present -> quiet. Otherwise a `teddy bear` box >= 0.3 -> scare. Otherwise nothing.

## Files

```text
app.py        the loop: PIR -> capture -> decode -> CocoDetector -> decide -> scare -> save
main.py       boot stub: imports app unless the `dev` flag file exists on the board
rules.py      decide(results, w, h, ...) on espdl-style dicts {"box","category","score"}
imgutil.py    jpeg_dimensions() (camera frame size from the JPEG header), draw_rectangle()
servo.py      Servo on a PWM pin; start_sweep()/stop() driven by machine.Timer
sound.py      play_wav() through machine.I2S (MAX98357A or similar)
test_rules.py laptop test of rules/imgutil, using a COCO yolov8s as a stand-in for the board model
```

## Hardware

- Kit: ESP32-P4 (32 MB PSRAM, 16 MB flash), ESP32-C6 for Wi-Fi, MIPI-CSI camera (the kit's
  SEN0173 5 MP Raspberry Pi camera), TF card slot, PDM microphone. No speaker output.
- PIR sensor: VCC 5 V (or 3.3 V, depends on the module), GND, OUT -> **GPIO 23** (`PIR_PIN`). Not GPIO 4:
  GPIO 2-5 are the ESP32-P4 JTAG pads and GPIO 4 (MTMS) has a default pull-up, so it reads 1 constantly.
- Servo: 5 V, GND, signal -> **GPIO 50** (`SERVO_PIN`). Power the servo from 5 V, not from a 3.3 V pin.
- Audio: PCM5102A stereo DAC over I2S: BCLK -> **GPIO 20**, LRCLK -> **GPIO 21**, DOUT -> **GPIO 22**
  (`sound.py`). Also wire VIN 3V3, GND, SCK -> GND, FMT -> GND, XSMT -> 3V3, FLT/DEMP -> GND. The DAC is
  line level, so put powered speakers, headphones or an amp on its output. A MAX98357A amp works on the
  same three I2S lines.
- TF card (optional): FAT32, mounted at `/sd` with the pins from the DFRobot examples (CLK 43, CMD 44,
  D0-D3 39-42). Photos go to `/sd/images` and sounds are read from `/sd/sounds`. Without a card the
  photos go to `/images` on the board's flash (newest 20 kept) and sounds come from `/sounds`,
  which `deploy.py --sounds` fills.
- Photo names are `result_YYYYMMDD_HHMMSS_<label>_p<person>_a<plush>.jpg`. The board has no
  battery clock: `deploy.py` syncs it from the PC before every reset (`--upload`, `--standalone`,
  `--dev`, `--run`) and the time survives those resets, but a power cycle puts it back to
  2000-01-01. Photos taken then are named `result_noclock_<seconds since boot>_...`; run
  `deploy.py --standalone` again to resync.
- On-board LED is GPIO 3. An external light on **GPIO 52** (`LIGHT_PIN`) switches with it: a single LED
  through ~220 ohm to GND, anything bigger through a MOSFET or relay module powered separately.

Pins marked as mine are free choices; **check them against the IO expansion board silkscreen** and
change the constants at the top of `main.py` / `sound.py`. Do not use GPIO 9, 12, 14-17 (ESP32-C6
SDIO + microphone), 39-44 (TF card), 7/8 (I2C), 24/25 (USB).

## Setup

Everything runs from the repo root with the project venv (`esptool` and `mpremote` are in
`requirements.txt`). Plug the kit into the laptop with the USB-C port that shows up as a COM port
(the ESP32-P4 port, not the ESP32-C6 one); check Device Manager > Ports.

1. **Flash the MicroPython firmware (once).** Downloads DFRobot's ESP32-P4 build (8 MB), erases
   the flash and writes it at **0x2000** (the address DFRobot specifies; 0x0 is wrong for this
   board):
   ```powershell
   .venv\Scripts\python esp32p4\deploy.py --flash
   ```
   If esptool cannot connect: hold **BOOT**, tap **RST**, release BOOT, run it again. If more than
   one COM port is present, add `--port COM7` (whatever yours is).
2. **Upload the code.** Copies the modules, `app.py` and the `main.py` stub to the board and resets
   it; the app runs at every boot unless the dev flag is set (see below):
   ```powershell
   .venv\Scripts\python esp32p4\deploy.py --upload
   ```
3. **Watch it.** Serial console at 115200; the script prints the camera frame size and one line
   per PIR trigger, e.g. `stuffed_animal  (person 0.00, plush 0.81, 1 boxes, 850 ms)`.
   `Ctrl-C` stops `main.py` and drops to the REPL (needed before re-uploading), `Ctrl-]` exits:
   ```powershell
   .venv\Scripts\python esp32p4\deploy.py --monitor
   ```
4. **Sound files.** The three clips the Pi uses (`dog.wav`, the scream, `scream_2.wav`) are already
   converted in `esp32p4/sounds/` (16 kHz mono 16-bit, loudness normalised, 258 KB total). Copy
   them over USB onto the board's flash; `main.py` picks one at random per scare, like the Pi's
   `sound.py`. Other WAVs are converted on the fly (no ffmpeg needed):
   ```powershell
   .venv\Scripts\python esp32p4\deploy.py --sounds                     # the three ready-made clips
   .venv\Scripts\python esp32p4\deploy.py --sounds new1.wav new2.wav   # convert + upload others
   ```
   They land in `/sounds/` on the board (the 0.66 s scream is 20 KB; the flash has megabytes
   free). Press Ctrl-C in the monitor first if `main.py` is running. Alternative without USB:
   `--convert-only some_folder`, then copy `some_folder\*.wav` into a `sounds` folder on the TF
   card with a card reader; `main.py` looks in `/sd/sounds` first, then `/sounds`.

Thonny works too (interpreter "MicroPython (ESP32)", the same COM port): open each file and
"Save as... > MicroPython device". The firmware link and 0x2000 address come from DFRobot's
tutorial: https://wiki.dfrobot.com/tutorial/22586.

## One camera.init() per boot (firmware limitation)

On this firmware only the **first** `camera.init()` after a hard reset delivers pictures. A second
`init()` in the same boot, after `deinit()` or after Ctrl-C interrupted a running script, comes
back with all-black frames (and while a script still holds the camera, `init()` fails with
`CSI init failed`). Two consequences, both handled by the tooling:

- The application lives in `app.py`; the board's `main.py` is a stub that imports it at boot
  **unless a file named `dev` exists** on the board. `deploy.py --dev` creates the flag and resets
  (board boots idle, for testing); `deploy.py --standalone` removes it and resets (normal operation).
- `deploy.py --run <script>` always sets the dev flag and hard-resets before running, so the script
  gets the one working init. A plain `mpremote run` does not; use `deploy.py --run`.

Within one boot `camera.capture()` can be called as often as you like; only `init()` is limited.

## Decoder quirk: pad the JPEG before decoding

**`JPEG decoding failed: Input data not enough` on valid frames.** The firmware's JPEG decoder
  reads past the end of its input; whether a frame trips it depends on the picture content (some
  scenes fail on most frames, others never). `app.py` appends `DECODE_PAD` zero bytes after the EOI
  marker before decoding, which makes those frames decode correctly. `test_idle.py` reproduces the
  failure (set `DECODE_PAD = 0`) and `test_decode_pad.py` measures the padding each saved frame needs.

## Hardware smoke test (LED + PIR only)

Before trusting the whole loop, check the wiring with a script that touches nothing but the LED
and the PIR: it blinks the LED five times, then lights it whenever the PIR reports motion.
```powershell
.venv\Scripts\python esp32p4\deploy.py --run esp32p4	est_led.py     # Ctrl-C to stop
```
`--run` executes the file on the board without installing it, so `main.py` is untouched and
starts again on the next reset.

Light only: `python esp32p4/deploy.py --run esp32p4/test_light.py` blinks the external light on GPIO 52
(with the on-board LED in step) and announces each state.

Everything, scaring on every trigger: `python esp32p4/deploy.py --run esp32p4/test_always_scare.py` runs the
full app but fires the light / servo / sound on every PIR trigger regardless of the detector's verdict (the
log and photo names still show the real label). `deploy.py --standalone` afterwards restores normal behaviour.
To run that mode **unplugged from the PC** (e.g. on a power bank): `deploy.py --always-scare` writes a
`scare_always` flag file to the flash and resets; the app then scares on every trigger at every boot until
`deploy.py --normal` removes it. `--run` scripts only run while the laptop is connected.

Servo only: `python esp32p4/deploy.py --run esp32p4/test_servo.py` steps to -90 / 0 / +90, then runs the
app's Timer-driven background sweep for 8 s, then detaches.

Sound only (no camera / PIR / servo): `python esp32p4/deploy.py --run esp32p4/test_sound.py` plays a
2 s 440 Hz tone generated on the board, then every WAV in `/sd/sounds` or `/sounds`.

## Tuning

- `ANIMAL_THRESHOLD` (0.3) and `HUMAN_THRESHOLD` (0.5) in `main.py`. The board's YOLO11n is
  smaller than the YOLOv8s used to pick these values; look at the printed scores on a few real
  triggers and adjust. If a plush is being called `cat` or `dog`, add those ids (15, 16) to
  `rules.PLUSH_IDS`.
- The detector runs at the camera's native JPEG size, read from the JPEG header at start-up. If a
  trigger takes too long, reduce the camera resolution (if the firmware's `camera.init()` accepts
  one) and keep detector/encoder in sync; `main.py` does that automatically from the first frame.
- `N_SOUNDS` and `COOLDOWN_S` as on the Pi.

## Testing on the laptop first

```powershell
.venv\Scripts\python esp32p4\test_rules.py
```
Checks `jpeg_dimensions` against Pillow, the drawing helper, and runs the decision rule on the
indoor plush photos and the ultralytics people photos with a COCO yolov8s (person / teddy bear),
the closest laptop stand-in for the on-board model. Expected: indoor -> `stuffed_animal`,
people -> `human`.

## If you need the custom model on the ESP32-P4

The stock MicroPython firmware only ships Espressif's pre-quantized models. Running the
raccoon/squirrel/groundhog/person detector on this board means an ESP-IDF (C++) project with
ESP-DL: train YOLO11n on `data/dataset.yaml`, export ONNX, quantize to `.espdl` with esp-ppq,
and reuse ESP-DL's YOLO11 pre/post-processing. That is a separate project; this folder is the
drop-in equivalent of the Pi script with the models the firmware already has.
