"""The image-level human / stuffed_animal / nothing rule used on the Raspberry Pi.

This mirrors `decide()` in pir_camera_animal_light.py (kept there as a copy on purpose: that script
runs on the Pi without the rest of this package). Change both together.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import yaml

HUMAN, PLUSH, NOTHING = "human", "stuffed_animal", "nothing"
LABELS = (HUMAN, PLUSH, NOTHING)

# (class id, confidence, normalised box width, normalised box height)
ScoredBox = tuple[int, float, float, float]


@dataclass(frozen=True)
class VerdictConfig:
    human_threshold: float = 0.5   # min person-box confidence to count as a human present
    min_area: float = 0.01         # ignore person boxes under this fraction of the frame (far pedestrians)
    animal_threshold: float = 0.3  # min non-person-box confidence for the sound
    imgsz: int = 640
    max_det: int = 20

    @property
    def conf_floor(self) -> float:
        """Lowest confidence that can change the verdict; pass it as `conf` to predict()."""
        return min(self.human_threshold, self.animal_threshold)

    @classmethod
    def from_yaml(cls, path: Path) -> "VerdictConfig":
        with open(path, encoding="utf-8") as f:
            v = (yaml.safe_load(f) or {}).get("verdict", {})
        return cls(**{k: v[k] for k in cls.__dataclass_fields__ if k in v})


def person_ids(names: dict[int, str] | list[str]) -> set[int]:
    """Ids of the class called 'person' (every other class counts as a plush)."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {int(i) for i, n in items if str(n).lower() == "person"}


def decide(boxes: Iterable[ScoredBox], persons: set[int], cfg: VerdictConfig) -> tuple[str, float, float]:
    """Return (label, best person conf, best plush conf) for the boxes of one image."""
    person = plush = 0.0
    for c, p, w, h in boxes:
        if int(c) in persons:
            if w * h >= cfg.min_area:
                person = max(person, p)
        else:
            plush = max(plush, p)
    if person >= cfg.human_threshold:
        return HUMAN, person, plush
    if plush >= cfg.animal_threshold:
        return PLUSH, person, plush
    return NOTHING, person, plush


def result_boxes(result) -> Iterator[ScoredBox]:
    """Boxes of an ultralytics Results object in the form decide() wants."""
    b = result.boxes
    if b is None or len(b) == 0:
        return
    for c, p, (w, h) in zip(b.cls.tolist(), b.conf.tolist(), b.xywhn[:, 2:].tolist()):
        yield int(c), float(p), float(w), float(h)


def truth(labels: Iterable[tuple[int, float, float, float, float]], persons: set[int], cfg: VerdictConfig) -> str:
    """Ground-truth verdict of an image from its YOLO label boxes (cls, cx, cy, w, h), confidence 1."""
    return decide(((c, 1.0, w, h) for c, _cx, _cy, w, h in labels), persons, cfg)[0]
