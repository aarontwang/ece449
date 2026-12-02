"""Status file + event log written by pir_camera_animal_light.py, read by dashboard/server.py.

Everything lands in <repo>/state/ (gitignored):
    status.json   the detector's current state, rewritten atomically on every change
    events.jsonl  one line per PIR trigger: verdict, confidences, image name, inference time
Both writers swallow OSError so a full SD card can never take the detector down.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Monitor:
    def __init__(self, state_dir: str | os.PathLike) -> None:
        self.dir = Path(state_dir)
        self.status_path = self.dir / "status.json"
        self.events_path = self.dir / "events.jsonl"
        self.status: dict = {"pid": os.getpid(), "started": time.time()}
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    def set(self, **fields) -> None:
        """Merge fields into the status and rewrite status.json (write-then-rename, so readers never see a partial file)."""
        self.status.update(fields, updated=time.time())
        tmp = self.status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.status), encoding="utf-8")
            os.replace(tmp, self.status_path)
        except OSError:
            pass

    def event(self, **fields) -> None:
        fields.setdefault("time", time.time())
        try:
            with open(self.events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(fields) + "\n")
        except OSError:
            pass
