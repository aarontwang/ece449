# ESP32-P4 port of `pir_camera_animal.py`

Same behaviour as the Raspberry Pi script, on the **DFRobot FireBeetle 2 ESP32-P4 AI Development
Kit** (DFR1237): PIR motion -> photo -> detector -> scream + servo when a stuffed animal is in frame and
no human is, annotated photo to the TF card. Two firmwares live in this folder:

- **MicroPython** (`app.py` + modules, DFRobot's firmware): quick to iterate, but stuck with the firmware's
  built-in COCO YOLO11n, so "stuffed animal" means `teddy bear` / any COCO animal class.
- **Native ESP-IDF with the fine-tuned YOLOv8n** (`espdl_app/`, C++ on ESP-DL): the 2-class
  `stuffed animal` / `person` model trained on our own photos, quantized to int8. See
  [Custom model: the fine-tuned YOLOv8n on the board](#custom-model-the-fine-tuned-yolov8n-on-the-board).

| | Raspberry Pi 5 (`../pir_camera_animal.py`) | ESP32-P4 MicroPython (`app.py`) | ESP32-P4 native (`espdl_app/`) |
|---|---|---|---|
| runtime | Python + ultralytics + NCNN | MicroPython (DFRobot firmware) + built-in ESP-DL | ESP-IDF 6.1 C++ + ESP-DL 3.3 |
| model | YOLO-World, prompts `person` / `stuffed animal` | firmware's YOLO11n COCO (80 classes) | **our fine-tuned YOLOv8n**, 2 classes, int8 `.espdl` |
| "stuffed animal" | prompt `stuffed animal` | COCO class 77 `teddy bear` (+ animal classes) | class `stuffed animal` |
| "human" | prompt `person` | COCO class 0 `person` | class `person` |
| detection time (800x640 frame) | ~1 s | ~0.8 s | ~1.4 s at 640 input, ~0.35 s at 320 (esp-dl yolo11n numbers) |
| sound | `aplay` to USB/HDMI audio | WAV over I2S to a DAC / amplifier board | same (I2S std driver) |
| servo while sound plays | thread | main loop steps between audio chunks | same |

Rule (unchanged, `rules.py`): a `person` box scoring >= 0.5 and covering >= 1 % of the frame means a
human is present -> quiet. Otherwise a `teddy bear` box >= 0.3 -> scare. Otherwise nothing.

## Files

MicroPython version (DFRobot firmware):

```text
app.py        the loop: PIR -> capture -> decode -> CocoDetector -> decide -> scare -> save
main.py       boot stub: imports app unless the `dev` flag file exists on the board
rules.py      decide(results, w, h, ...) on espdl-style dicts {"box","category","score"}
imgutil.py    jpeg_dimensions() (camera frame size from the JPEG header), draw_rectangle()
servo.py      Servo on a PWM pin; start_sweep()/stop() driven by machine.Timer
sound.py      play_wav() through machine.I2S (MAX98357A or similar)
test_rules.py laptop test of rules/imgutil, using a COCO yolov8s as a stand-in for the board model
espdl_app/    native ESP-IDF firmware with the fine-tuned YOLOv8n (see the last section)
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

## Custom model: the fine-tuned YOLOv8n on the board

DFRobot's MicroPython firmware cannot load a model file, so the custom detector runs in a native ESP-IDF
firmware, `espdl_app/`, that replaces MicroPython on the chip. It is `app.py` written in C++ on top of
Espressif's ESP-DL: same pins, same rule, same photo/sound/servo behaviour, plus the model partition.
(`deploy.py --flash --upload` puts MicroPython back whenever you want.)

```text
best.pt (yolov8n fine-tuned on data_binary)                            train.py / slurm/train_binary.sbatch task 2
  -> best_esp640.onnx     ESP head: 6 raw outputs box0/score0/box1/score1/box2/score2   export_espdl.py
  -> best_esp640_esp32p4.espdl   int8, esp-ppq, calibrated on our own photos           export_espdl.py
  -> espdl_app/model/animal_detect.espdl + main/model_meta.h                            export_espdl.py (copies)
  -> flashed into the `model` partition                                                deploy.py --idf flash
```

On the board ESP-DL's `yolo11PostProcessor` does the DFL box decode, sigmoid and NMS; the YOLOv8 and
YOLO11 detect heads are identical (3 scales, 16-bin DFL, class logits), and the class count is read from
the tensor, so a 2-class YOLOv8n needs no C++ changes. The same decode is implemented in numpy inside
`export_espdl.py`, which scores the float ONNX **and** the quantized model with the verdict rule on the
val split before anything is flashed (expect a point or two of accuracy lost to int8; `--quant-preset bias`
and more `--calib-n` help, `--imgsz 320` costs accuracy on tiny plushes but is 4x faster).

### Toolchain (once)

1. **ESP-IDF v6.1** via Espressif's installer (eim), the default Windows layout `C:\esp\v6.1\esp-idf` +
   `C:\Espressif\tools`. `deploy.py --idf` sources the eim PowerShell activation script
   (`IDF_ACTIVATE` env var overrides the path); on Linux/macOS have `idf.py` on PATH instead.
2. **Quantization venv.** esp-ppq pins Python <3.13 but runs on 3.13:
   ```powershell
   py -3.13 -m venv .venv-espdl
   .venv-espdl\Scripts\pip install --ignore-requires-python "esp-ppq @ git+https://github.com/espressif/esp-ppq.git"
   .venv-espdl\Scripts\pip install torch torchvision ultralytics pyyaml
   ```
   (The project `.venv` keeps working for everything else; esp-ppq needs its own onnx/onnxsim pins.)

### Train, export, flash

```powershell
# 1. train yolov8n on the 2-class dataset (cluster: sbatch --array=2 slurm/train_binary.sbatch)
python train.py --data data_binary/dataset.yaml --model yolov8n.pt --name binary_v8n
python evaluate_binary.py --weights runs/detect/binary_v8n/weights/best.pt

# 2. export + quantize + evaluate (prints the ONNX-vs-ultralytics check and two confusion matrices)
.venv-espdl\Scripts\python export_espdl.py --weights runs/detect/binary_v8n/weights/best.pt           # 640 input
.venv-espdl\Scripts\python export_espdl.py --weights runs/detect/binary_v8n/weights/best.pt --imgsz 320

# 3. build + flash the firmware (first build downloads esp-dl and the camera driver, ~5 min)
python esp32p4/deploy.py --idf build
python esp32p4/deploy.py --idf flash --idf monitor          # Ctrl-] leaves the monitor
python esp32p4/deploy.py --idf model-flash                  # after a new export: only the model partition
```

The monitor shows the model self-test (`export_espdl.py` embeds a test vector; `detector: model self-test
passed` means the flashed file computes what the PC computed), the memory profile, one warm-up detection
and then `ready -- normal detection`. Per trigger: `stuffed_animal  (person 0.00, plush 0.81, 1420 ms)  boxes:
stuffed animal 0.81`, then `Kachow` / `staying quiet`, then the saved path.

### What is where (`espdl_app/`)

```text
main/app_main.cpp   the loop (port of app.py): PIR -> capture -> detector -> rules -> scare -> save
main/camera.cpp     OV5647 over 2-lane MIPI CSI + ISP (RAW8 -> RGB888 800x640), same stack as the DFRobot firmware
main/detector.cpp   AnimalDetector: dl::Model from the `model` partition + letterbox preprocessor + yolo11PostProcessor
main/rules.cpp      decide(): person >= 0.5 & >= 1 % area -> human; plush >= 0.3 -> stuffed_animal; else nothing
main/servo.cpp      LEDC 50 Hz servo        main/sound.cpp  I2S WAV player        main/storage.cpp  TF card + flash FAT + NVS
main/model_meta.h   generated: class names, person id, input size (keeps C++ and the exported model in sync)
main/Kconfig.projbuild   pins, thresholds, camera size, test mode  ->  deploy.py --idf menuconfig, menu "Animal scarer"
model/animal_detect.espdl   the model that gets flashed (tracked in git; ~3-4 MB)
partitions.csv      4 MB app, 6 MB `model`, 4 MB FAT `storage` (sounds from ../sounds/ + /flash/images fallback)
```

Differences from the MicroPython app:

- **Photos** are `result_b<boot>_<uptime s>_<label>_p<..>_a<..>.jpg` (boot counter in NVS, no clock sync).
- **Sounds** are built into the FAT image from `esp32p4/sounds/*.wav` and flashed with the app; a
  `sounds/` folder on the TF card is used first, as before. Photos saved on the flash are lost on
  `--idf flash` (use `--idf app-flash` to update only the program).
- **Test mode**: `CONFIG_APP_SCARE_ALWAYS` in menuconfig, or a file named `scare_always` in the root of the
  TF card or the flash storage. No `dev` flag: there is no REPL; `--idf monitor` just watches the log.
- **Colours**: if people look blue in the saved photos the ISP delivers BGR; set "frames arrive as BGR"
  in menuconfig (it only affects the detector input order and the drawing).
- Camera reset / power-down pins default to none (the kit powers the module permanently); the sensor is
  detected on SCL 8 / SDA 7 at boot and the log lists its formats.

### Alternative: Espressif's ESP-VISION MicroPython

Espressif now publishes its own MicroPython for the P4 (`github.com/espressif/esp-vision`) whose `espdl`
module loads `.espdl` files from the card (`espdl.YOLO11(path, score=, nms=)`), i.e. the same model file
`export_espdl.py` produces would work from Python. It has no board definition for the DFRobot kit yet
(camera pins match Espressif's P4 Function-EV board, SCL 8 / SDA 7, so adding one is mostly the TF card
and LED pins); if you prefer MicroPython over C++, that is the route to try.
