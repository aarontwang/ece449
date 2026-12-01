"""Flash DFRobot's MicroPython firmware onto the FireBeetle 2 ESP32-P4 and upload this folder's code.

Run from the repo root with the project venv (esptool + mpremote are installed in it):

    python esp32p4/deploy.py --flash            # once: download firmware, erase, write at 0x2000
    python esp32p4/deploy.py --upload           # copy app.py + main.py stub + modules to the board
    python esp32p4/deploy.py --flash --upload   # both
    python esp32p4/deploy.py --monitor          # serial console (Ctrl-] to quit), Ctrl-C stops the app
    python esp32p4/deploy.py --run esp32p4/test_led.py   # dev flag + hard reset, then run the script
    python esp32p4/deploy.py --dev              # board boots idle (app.py not started) until --standalone
    python esp32p4/deploy.py --standalone       # app.py runs at boot again (normal operation)
    python esp32p4/deploy.py --upload --port COM7

Only the FIRST camera.init() after a hard reset works on this firmware (later ones give black
frames), so --run always creates the `dev` flag and hard-resets first, and the app is started by
the main.py stub only when the flag is absent.
    python esp32p4/deploy.py --sounds           # upload the converted clips in esp32p4/sounds/ to /sounds/ on the board
    python esp32p4/deploy.py --sounds "murder-scream-loud_C#_major.wav" other.wav
                                                # convert other WAVs to 16 kHz mono 16-bit and upload them
    python esp32p4/deploy.py --sounds scream.wav --convert-only out_dir
                                                # just convert (then copy out_dir/*.wav to the TF card's sounds/ folder)

The port is auto-detected when exactly one serial port is present. Plug the kit in through the
USB-C port that shows up as a COM port (the ESP32-P4 one). If esptool cannot connect, hold BOOT,
tap RST, release BOOT, and run again.

Native ESP-IDF firmware with the fine-tuned YOLOv8n (esp32p4/espdl_app/, see README "Custom model"):
    python esp32p4/deploy.py --idf build            # idf.py build (needs the ESP-IDF install, see IDF_ACTIVATE)
    python esp32p4/deploy.py --idf flash --idf monitor   # erase nothing, write bootloader+app+model+sounds, then watch
    python esp32p4/deploy.py --idf model-flash      # only the `model` partition after re-running export_espdl.py
    python esp32p4/deploy.py --idf menuconfig       # pins / thresholds / camera options (menu "Animal scarer")
    python esp32p4/deploy.py --idf fullclean
Going back to MicroPython afterwards is `--flash --upload` again (it erases the chip first).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRMWARE_URL = "https://dfimg.dfrobot.com/62d52567aa9508d63a4247a1/wikien/a1423113b160fdd6fc83f02ab7528b40.bin"
FIRMWARE = HERE / "firmware" / "dfrobot_esp32p4_micropython.bin"   # gitignored, ~8 MB
FLASH_ADDR = "0x2000"            # DFRobot's P4 build; 0x0 would brick the boot flow
BOARD_FILES = ["rules.py", "imgutil.py", "servo.py", "sound.py", "app.py", "main.py"]   # sounds go via --sounds
DEV_FLAG = "dev"                 # file on the board's root: present -> main.py does not start app.py
SCARE_FLAG = "scare_always"      # file on the board's root: present -> app.py scares on every trigger
RESET_WAIT_S = 4                 # time for the board to reboot and the COM port to re-enumerate
PY = sys.executable

# ESP-IDF (for --idf). The Espressif installer (eim) writes an activation script per IDF version; this is the
# default location on Windows. Override with the IDF_ACTIVATE environment variable, or just run idf.py yourself
# from an "ESP-IDF PowerShell" inside esp32p4/espdl_app/.
IDF_APP = HERE / "espdl_app"
IDF_ACTIVATE = Path(os.environ.get("IDF_ACTIVATE", r"C:\Espressif\tools\Microsoft.v6.1.PowerShell_profile.ps1"))


def run(*args: str) -> None:
    print("$", " ".join(args))
    subprocess.run(list(args), check=True)


def find_port(explicit: str | None) -> str:
    if explicit:
        return explicit
    from serial.tools import list_ports

    ports = [p for p in list_ports.comports()]
    if len(ports) == 1:
        print(f"using {ports[0].device} ({ports[0].description})")
        return ports[0].device
    listing = "\n".join(f"  {p.device}: {p.description}" for p in ports) or "  (none)"
    raise SystemExit(f"{len(ports)} serial ports found, pass --port:\n{listing}")


def download_firmware() -> Path:
    if FIRMWARE.exists() and FIRMWARE.stat().st_size > 1_000_000:
        print(f"firmware cached: {FIRMWARE} ({FIRMWARE.stat().st_size / 1e6:.1f} MB)")
        return FIRMWARE
    FIRMWARE.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {FIRMWARE_URL}")
    with urllib.request.urlopen(FIRMWARE_URL, timeout=120) as r, open(FIRMWARE, "wb") as f:
        f.write(r.read())
    print(f"saved {FIRMWARE} ({FIRMWARE.stat().st_size / 1e6:.1f} MB)")
    return FIRMWARE


def flash(port: str, baud: int) -> None:
    fw = download_firmware()
    run(PY, "-m", "esptool", "--chip", "esp32p4", "--port", port, "--baud", str(baud), "erase-flash")
    run(PY, "-m", "esptool", "--chip", "esp32p4", "--port", port, "--baud", str(baud),
        "write-flash", FLASH_ADDR, str(fw))
    print("flashed. The board reboots into MicroPython; give it ~10 s before --upload.")


def upload(port: str) -> None:
    args = [PY, "-m", "mpremote", "connect", port]
    for name in BOARD_FILES:
        args += ["cp", str(HERE / name), f":{name}", "+"]
    args += ["ls"]
    run(*args)
    # leftover from the manual workaround (os.rename('main.py', 'main_off.py')); harmless but confusing
    subprocess.run([PY, "-m", "mpremote", "connect", port, "rm", ":main_off.py"],
                   capture_output=True)
    hard_reset(port)
    print("uploaded. The app starts at boot unless the dev flag is set (--dev / --standalone to switch).")


def hard_reset(port: str) -> None:
    """Set the board's clock from this PC, machine.reset() via mpremote, then wait for the USB port.

    The board has no battery-backed clock: after a power cycle the RTC restarts at 2000-01-01 and
    the photo filenames carry that date.  The time survives machine.reset(), so syncing it before
    every reset keeps the names right for as long as the board stays powered."""
    run(PY, "-m", "mpremote", "connect", port, "rtc", "--set")
    run(PY, "-m", "mpremote", "connect", port, "reset")
    import time

    time.sleep(RESET_WAIT_S)


def set_scare_flag(port: str, on: bool) -> None:
    """Create or remove the `scare_always` file (app.py then fires on every PIR trigger), clear the dev
    flag so the app runs at boot, and hard-reset.  Works unplugged from the PC: it is a file on the flash."""
    if on:
        run(PY, "-m", "mpremote", "connect", port, "touch", f":{SCARE_FLAG}")
    else:
        subprocess.run([PY, "-m", "mpremote", "connect", port, "rm", f":{SCARE_FLAG}"], capture_output=True)
    subprocess.run([PY, "-m", "mpremote", "connect", port, "rm", f":{DEV_FLAG}"], capture_output=True)
    hard_reset(port)
    print("always-scare %s; the board boots into app.py %s"
          % ("ON" if on else "OFF", "and scares on every trigger" if on else "with normal detection"))


def set_dev_flag(port: str, on: bool) -> None:
    """Create or remove the `dev` file that tells main.py not to start app.py, then hard-reset."""
    if on:
        run(PY, "-m", "mpremote", "connect", port, "touch", f":{DEV_FLAG}")
    else:
        subprocess.run([PY, "-m", "mpremote", "connect", port, "rm", f":{DEV_FLAG}"], capture_output=True)
    hard_reset(port)
    print("dev flag %s: the board now boots %s" % ("set" if on else "cleared", "idle" if on else "into app.py"))


def convert_wav(src: Path, dst: Path, rate: int = 16000) -> None:
    """Any PCM WAV -> 16-bit mono `rate` Hz WAV (what sound.py streams to the I2S amp). numpy only, no ffmpeg."""
    import wave

    import numpy as np

    with wave.open(str(src), "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int8).astype(np.int32) << 16))
             .astype(np.float32) / 8388608.0)
    else:
        raise SystemExit(f"{src}: unsupported sample width {width}")
    x = x.reshape(-1, ch).mean(axis=1)                       # stereo -> mono
    if sr != rate:
        t_new = np.arange(0, len(x) / sr, 1.0 / rate)
        x = np.interp(t_new, np.arange(len(x)) / sr, x)      # linear resample (fine for a scream)
    peak = float(np.max(np.abs(x))) or 1.0
    x = x / peak * 0.95                                      # normalise so every clip is equally loud
    pcm = (x * 32767).astype("<i2").tobytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    print(f"{src.name}: {ch}ch {sr} Hz {width * 8}-bit {n / sr:.2f}s -> {dst} ({dst.stat().st_size // 1024} KB)")


def convert_sounds(files: list[str], out_dir: Path) -> list[Path]:
    out = []
    for f in files:
        src = Path(f)
        if not src.exists():
            raise SystemExit(f"{src} not found")
        dst = out_dir / (src.stem.replace(" ", "_").replace("#", "sharp") + ".wav")
        convert_wav(src, dst)
        out.append(dst)
    return out


def upload_sounds(port: str, files: list[Path]) -> None:
    args = [PY, "-m", "mpremote", "connect", port, "mkdir", ":sounds", "+"]
    for f in files:
        args += ["cp", str(f), f":sounds/{f.name}", "+"]
    args += ["ls", ":sounds"]
    try:
        run(*args)
    except subprocess.CalledProcessError:
        # mkdir fails when the folder already exists; retry without it
        args = [PY, "-m", "mpremote", "connect", port]
        for f in files:
            args += ["cp", str(f), f":sounds/{f.name}", "+"]
        args += ["ls", ":sounds"]
        run(*args)
    print("sounds uploaded to /sounds on the board; main.py picks one at random per scare")


def monitor(port: str) -> None:
    run(PY, "-m", "mpremote", "connect", port, "repl")


def idf_run(commands: list[str], port: str | None) -> None:
    """Run `idf.py <commands>` in esp32p4/espdl_app with the ESP-IDF environment activated.

    Windows: sources the eim PowerShell activation script, then idf.py. Elsewhere: assumes `idf.py` is already
    on PATH (`. $IDF_PATH/export.sh`). flash/monitor get the serial port when one is known."""
    if not (IDF_APP / "CMakeLists.txt").exists():
        raise SystemExit(f"{IDF_APP} is missing")
    if not (IDF_APP / "model" / "animal_detect.espdl").exists() and any(c in ("build", "flash") for c in commands):
        print("warning: esp32p4/espdl_app/model/animal_detect.espdl is missing; run export_espdl.py first "
              "(the firmware builds but detection is disabled)")
    needs_port = any(c in ("flash", "app-flash", "model-flash", "storage-flash", "monitor", "erase-flash") for c in commands)
    idf_args = (["-p", port] if (port and needs_port) else []) + commands
    if os.name == "nt":
        if not IDF_ACTIVATE.exists():
            raise SystemExit(f"ESP-IDF activation script not found: {IDF_ACTIVATE}\n"
                             "Install ESP-IDF with Espressif's installer (eim) or set IDF_ACTIVATE to your "
                             "Microsoft.<version>.PowerShell_profile.ps1")
        quoted = " ".join(f"'{a}'" for a in idf_args)
        script = (f". '{IDF_ACTIVATE}' | Out-Null; Set-Location '{IDF_APP}'; idf.py {quoted}; exit $LASTEXITCODE")
        print(f"$ idf.py {' '.join(idf_args)}   (in {IDF_APP})", flush=True)
        env = {k: v for k, v in os.environ.items() if k != "MSYSTEM"}   # idf.py refuses to run under a Git Bash env
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], check=True, env=env)
    else:
        run("idf.py", "-C", str(IDF_APP), *idf_args)


def run_script(port: str, script: str) -> None:
    """Execute a local .py on the board; output streams here.

    Only the first camera.init() after a hard reset delivers frames on this firmware, so: set the
    dev flag (main.py then leaves the camera alone), hard-reset, and run the script on the fresh boot.
    The flag stays set afterwards; --standalone puts the app back in charge."""
    set_dev_flag(port, True)
    run(PY, "-m", "mpremote", "connect", port, "run", script)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="serial port, e.g. COM7 (auto if only one)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--flash", action="store_true", help="erase and write the MicroPython firmware")
    ap.add_argument("--upload", action="store_true", help="copy the .py files and reset")
    ap.add_argument("--monitor", action="store_true", help="open the serial REPL")
    ap.add_argument("--run", metavar="SCRIPT", default=None,
                    help="set the dev flag, hard-reset, then run a local script on the board; Ctrl-C stops it")
    ap.add_argument("--dev", action="store_true", help="create the dev flag and reset: board boots idle")
    ap.add_argument("--standalone", action="store_true", help="remove the dev flag and reset: app.py runs at boot")
    ap.add_argument("--always-scare", action="store_true",
                    help="app.py runs at boot and scares on EVERY trigger (flag file on the flash); survives power cycles")
    ap.add_argument("--normal", action="store_true", help="remove the always-scare flag: app.py runs at boot with detection")
    ap.add_argument("--download-only", action="store_true", help="just fetch the firmware file")
    ap.add_argument("--sounds", nargs="*", metavar="WAV", default=None,
                    help="WAV files to convert (16 kHz mono 16-bit) and copy to /sounds/ on the board; "
                         "with no files, uploads the ready-made esp32p4/sounds/*.wav")
    ap.add_argument("--convert-only", metavar="DIR", default=None,
                    help="with --sounds: write the converted files to DIR (for the TF card) and do not touch the board")
    ap.add_argument("--idf", action="append", metavar="CMD", default=None,
                    help="run idf.py CMD in esp32p4/espdl_app (the native firmware with the custom YOLOv8n): "
                         "build, flash, monitor, model-flash, app-flash, menuconfig, fullclean, ...; repeatable, "
                         "e.g. --idf flash --idf monitor")
    args = ap.parse_args()

    if args.idf:
        # the native firmware replaces MicroPython on the chip; nothing else on this command line makes sense with it
        if any([args.flash, args.upload, args.monitor, args.sounds, args.run, args.dev, args.standalone,
                args.always_scare, args.normal]):
            ap.error("--idf cannot be combined with the MicroPython options")
        needs_port = any(c in ("flash", "app-flash", "model-flash", "storage-flash", "monitor", "erase-flash") for c in args.idf)
        idf_run(args.idf, find_port(args.port) if (args.port or needs_port) else None)
        return

    if args.download_only:
        download_firmware()
        return
    if args.sounds is not None and not args.sounds:
        args.sounds = sorted(str(p) for p in (HERE / "sounds").glob("*.wav"))
        if not args.sounds:
            ap.error("no WAV files given and esp32p4/sounds/ is empty")
        print("using", args.sounds)
    if args.sounds and args.convert_only:
        convert_sounds(args.sounds, Path(args.convert_only))
        return
    if args.dev and args.standalone:
        ap.error("--dev and --standalone are mutually exclusive")
    if args.always_scare and args.normal:
        ap.error("--always-scare and --normal are mutually exclusive")
    if not (args.flash or args.upload or args.monitor or args.sounds or args.run or args.dev or args.standalone
            or args.always_scare or args.normal):
        ap.error("nothing to do: pass --flash, --upload, --sounds, --run, --dev, --standalone, --always-scare, --normal and/or --monitor")
    port = find_port(args.port)
    if args.sounds:
        upload_sounds(port, convert_sounds(args.sounds, HERE / "firmware" / "sounds"))
    if args.flash:
        flash(port, args.baud)
        if args.upload:
            import time
            time.sleep(10)
    if args.upload:
        upload(port)
    if args.dev:
        set_dev_flag(port, True)
    if args.standalone:
        set_dev_flag(port, False)
    if args.always_scare:
        set_scare_flag(port, True)
    if args.normal:
        set_scare_flag(port, False)
    if args.run:
        run_script(port, args.run)
    if args.monitor:
        monitor(port)


if __name__ == "__main__":
    main()
