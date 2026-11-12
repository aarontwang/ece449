"""Flash DFRobot's MicroPython firmware onto the FireBeetle 2 ESP32-P4 and upload this folder's code.

Run from the repo root with the project venv (esptool + mpremote are installed in it):

    python esp32p4/deploy.py --flash            # once: download firmware, erase, write at 0x2000
    python esp32p4/deploy.py --upload           # copy rules/imgutil/servo/sound/main.py to the board
    python esp32p4/deploy.py --flash --upload   # both
    python esp32p4/deploy.py --monitor          # serial console (Ctrl-] to quit), Ctrl-C stops main.py
    python esp32p4/deploy.py --upload --port COM7

The port is auto-detected when exactly one serial port is present. Plug the kit in through the
USB-C port that shows up as a COM port (the ESP32-P4 one). If esptool cannot connect, hold BOOT,
tap RST, release BOOT, and run again.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRMWARE_URL = "https://dfimg.dfrobot.com/62d52567aa9508d63a4247a1/wikien/a1423113b160fdd6fc83f02ab7528b40.bin"
FIRMWARE = HERE / "firmware" / "dfrobot_esp32p4_micropython.bin"   # gitignored, ~8 MB
FLASH_ADDR = "0x2000"            # DFRobot's P4 build; 0x0 would brick the boot flow
BOARD_FILES = ["rules.py", "imgutil.py", "servo.py", "sound.py", "main.py"]
PY = sys.executable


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
    args += ["ls", "+", "reset"]
    run(*args)
    print("uploaded; main.py starts on reset. Use --monitor to watch it.")


def monitor(port: str) -> None:
    run(PY, "-m", "mpremote", "connect", port, "repl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="serial port, e.g. COM7 (auto if only one)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--flash", action="store_true", help="erase and write the MicroPython firmware")
    ap.add_argument("--upload", action="store_true", help="copy the .py files and reset")
    ap.add_argument("--monitor", action="store_true", help="open the serial REPL")
    ap.add_argument("--download-only", action="store_true", help="just fetch the firmware file")
    args = ap.parse_args()

    if args.download_only:
        download_firmware()
        return
    if not (args.flash or args.upload or args.monitor):
        ap.error("nothing to do: pass --flash, --upload and/or --monitor")
    port = find_port(args.port)
    if args.flash:
        flash(port, args.baud)
        if args.upload:
            import time
            time.sleep(10)
    if args.upload:
        upload(port)
    if args.monitor:
        monitor(port)


if __name__ == "__main__":
    main()
