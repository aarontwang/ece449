"""Read-only web dashboard for the Pi: detector state, system health, recent captures, service log.

Standard library only (no pip install on the Pi). Reads what pir_camera_animal_light.py writes through
monitor.py (state/status.json, state/events.jsonl) plus the annotated photos in images/, and asks the OS
for temperature, throttling, memory, disk and the systemd journal of the detector unit.

    python dashboard/server.py                  # http://<pi>:8080
    python dashboard/server.py --port 80        # needs root or a capability
    python dashboard/server.py --repo ~/ece449 --unit animal-scarer

Routes:  /  /api/status  /api/events?limit=N  /api/log?lines=N  /images/<name>
There is no authentication: keep it on the LAN or a Tailscale network, never port-forward it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
INDEX = HERE / "index.html"
# result_20261124_111848_stuffed_animal_p0.00_a0.56.jpg  (what pir_camera_animal_light.py saves)
IMAGE_RE = re.compile(r"^result_(\d{8})_(\d{6})_(human|stuffed_animal|nothing)_p(\d+\.\d+)_a(\d+\.\d+)\.jpg$")

# vcgencmd get_throttled bits (https://www.raspberrypi.com/documentation/computers/os.html#get_throttled)
THROTTLE_BITS = {
    0: "under-voltage now", 1: "frequency capped now", 2: "throttled now", 3: "soft temp limit now",
    16: "under-voltage occurred", 17: "frequency capped occurred", 18: "throttled occurred", 19: "soft temp limit occurred",
}


class Settings:
    repo: Path
    unit: str
    poll_cache: float = 2.0


S = Settings()
_cache: dict[str, tuple[float, object]] = {}


def cached(key: str, fn):
    """Cheap memo so a page polling every few seconds does not run vcgencmd/journalctl for every viewer."""
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < S.poll_cache:
        return hit[1]
    val = fn()
    _cache[key] = (now, val)
    return val


# ----------------------------------------------------------------------------- detector state
def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def detector_status() -> dict:
    st = read_json(S.repo / "state" / "status.json")
    alive = pid_alive(st.get("pid"))
    if not alive and st:
        st["state"] = "offline"
    st["alive"] = alive
    return st


def events_from_images() -> dict[str, dict]:
    out = {}
    try:
        names = os.listdir(S.repo / "images")
    except OSError:
        return out
    for n in names:
        m = IMAGE_RE.match(n)
        if not m:
            continue
        d, t, label, person, plush = m.groups()
        ts = datetime.strptime(d + t, "%Y%m%d%H%M%S").timestamp()
        out[n] = {"time": ts, "label": label, "person": float(person), "plush": float(plush), "image": n}
    return out


def events_from_log(max_lines: int = 5000) -> dict[str, dict]:
    path = S.repo / "state" / "events.jsonl"
    out = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-max_lines:]
    except OSError:
        return out
    for ln in lines:
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        if ev.get("image"):
            out[ev["image"]] = ev
    return out


def all_events() -> list[dict]:
    def build():
        imgs = events_from_images()
        evs = events_from_log()
        merged = {**imgs, **{k: {**imgs.get(k, {}), **v} for k, v in evs.items()}}
        for k, ev in merged.items():
            ev["has_image"] = k in imgs
        return sorted(merged.values(), key=lambda e: e.get("time", 0), reverse=True)
    return cached("events", build)


def counts(events: list[dict]) -> dict:
    today = date.today()
    tod = {"human": 0, "stuffed_animal": 0, "nothing": 0}
    for ev in events:
        if datetime.fromtimestamp(ev.get("time", 0)).date() == today and ev.get("label") in tod:
            tod[ev["label"]] += 1
    return {"today": tod, "total": len(events)}


# ----------------------------------------------------------------------------- system health
def read_first(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.readline().strip()
    except OSError:
        return None


def run(cmd: list[str], timeout: float = 3) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def throttled() -> dict:
    out = run(["vcgencmd", "get_throttled"])
    m = re.search(r"0x([0-9a-fA-F]+)", out or "")
    if not m:
        return {"raw": None, "flags": [], "ok": None, "now": False}
    val = int(m.group(1), 16)
    flags = [name for bit, name in THROTTLE_BITS.items() if val & (1 << bit)]
    return {"raw": f"0x{val:x}", "flags": flags, "ok": val == 0, "now": bool(val & 0xF)}


def lan_ip() -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))     # no packet is sent; picks the default-route interface
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def system_info() -> dict:
    def build():
        info: dict = {"host": socket.gethostname(), "ip": lan_ip(), "time": time.time()}
        t = read_first("/sys/class/thermal/thermal_zone0/temp")
        info["temp_c"] = round(int(t) / 1000, 1) if t and t.lstrip("-").isdigit() else None
        f = read_first("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        info["cpu_mhz"] = int(f) // 1000 if f and f.isdigit() else None
        up = read_first("/proc/uptime")
        info["uptime_s"] = float(up.split()[0]) if up else None
        try:
            info["load"] = [round(x, 2) for x in os.getloadavg()]
        except (OSError, AttributeError):
            info["load"] = None
        mem = {}
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for ln in fh:
                    k, v = ln.split(":", 1)
                    if k in ("MemTotal", "MemAvailable"):
                        mem[k] = int(v.split()[0]) * 1024
        except OSError:
            pass
        info["mem_total"] = mem.get("MemTotal")
        info["mem_used"] = mem["MemTotal"] - mem["MemAvailable"] if len(mem) == 2 else None
        try:
            du = shutil.disk_usage(S.repo)
            info["disk_total"], info["disk_free"] = du.total, du.free
        except OSError:
            info["disk_total"] = info["disk_free"] = None
        info["throttled"] = throttled()
        ts = run(["tailscale", "ip", "-4"], timeout=2)
        info["tailscale_ip"] = ts.splitlines()[0] if ts else None
        return info
    return cached("system", build)


def service_log(lines: int) -> dict:
    def build():
        out = run(["journalctl", "-u", S.unit, "-n", str(lines), "--no-pager", "-o", "short-iso"], timeout=5)
        if out:
            return {"source": f"journalctl -u {S.unit}", "text": out}
        fallback = S.repo / "state" / "detector.log"
        try:
            txt = "\n".join(fallback.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
            return {"source": str(fallback), "text": txt}
        except OSError:
            return {"source": None, "text": "(no journal entries for the unit and no state/detector.log)"}
    return cached(f"log{lines}", build)


# ----------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "scarer-dashboard/1.0"

    def log_message(self, fmt, *args):  # one line per poll is noise in the journal; keep page/image hits only
        if "/api/" not in (args[0] if args else ""):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_bytes(self, body: bytes, ctype: str, status: int = 200, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, obj, status: int = 200) -> None:
        self.send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        path = url.path
        try:
            if path in ("/", "/index.html"):
                self.send_bytes(INDEX.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                evs = all_events()
                self.send_json({"detector": detector_status(), "system": system_info(), "counts": counts(evs),
                                "server_time": time.time()})
            elif path == "/api/events":
                limit = max(1, min(int(q.get("limit", ["50"])[0]), 1000))
                self.send_json(all_events()[:limit])
            elif path == "/api/log":
                lines = max(5, min(int(q.get("lines", ["80"])[0]), 2000))
                self.send_json(service_log(lines))
            elif path.startswith("/images/"):
                name = os.path.basename(path[len("/images/"):])
                if not IMAGE_RE.match(name):
                    return self.send_json({"error": "not found"}, 404)
                f = S.repo / "images" / name
                try:
                    self.send_bytes(f.read_bytes(), "image/jpeg", cache="public, max-age=86400")
                except OSError:
                    self.send_json({"error": "not found"}, 404)
            else:
                self.send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # keep the server up whatever one request does
            self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--repo", default=str(HERE.parent), help="the ece449 checkout (images/ and state/ live here)")
    ap.add_argument("--unit", default="animal-scarer", help="systemd unit whose journal the Log panel shows")
    args = ap.parse_args()
    S.repo = Path(args.repo).expanduser().resolve()
    S.unit = args.unit
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"dashboard on http://{lan_ip() or args.host}:{args.port}/  repo={S.repo}  unit={S.unit}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
