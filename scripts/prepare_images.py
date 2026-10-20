"""Step 1: data/<class>/*.JPG  ->  data/images/<stem>.jpg (resized) + data/image_classes.csv

The class folder is recorded per image and later used (a) as the ground-truth class when
bootstrapping boxes and (b) for a stratified train/val split. Resizing the 4592x3448 camera
originals to a 1280px long side makes CPU training many times faster; YOLO labels are
normalised so they are unaffected by the resize.

Usage:
    python scripts/prepare_images.py              # process new/changed images only
    python scripts/prepare_images.py --force      # redo everything
    python scripts/prepare_images.py --max-side 1600
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yolo_pipeline.common import IndexRow, list_images, write_index  # noqa: E402
from yolo_pipeline.config import IMAGES, INDEX_CSV, RAW, RESERVED_DIRS, ROOT, load_classes  # noqa: E402


def resize_one(src: Path, dst: Path, max_side: int, quality: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)  # bake camera orientation into pixels
        im = im.convert("RGB")
        scale = max_side / max(im.size)
        if scale < 1.0:
            new_size = (round(im.width * scale), round(im.height * scale))
            im = im.resize(new_size, Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, "JPEG", quality=quality, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-side", type=int, default=1280, help="long-side pixels of working copies")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality of working copies")
    ap.add_argument("--force", action="store_true", help="re-create copies even if up to date")
    args = ap.parse_args()

    specs = load_classes()
    known = {c.name for c in specs}
    if not RAW.is_dir():
        raise SystemExit(f"{RAW} does not exist. Create data/<class>/ folders and move photos in.")

    folders = sorted(p for p in RAW.iterdir() if p.is_dir() and p.name not in RESERVED_DIRS)
    unknown = [p.name for p in folders if p.name not in known]
    if unknown:
        raise SystemExit(
            f"Folders in data/ not listed in classes.yaml: {unknown}. "
            "Add them to classes.yaml (append at the end) or rename the folders."
        )
    missing = sorted(known - {p.name for p in folders})
    if missing:
        print(f"note: no data/ folder for classes {missing} (fine if they have no images yet)")

    rows: list[IndexRow] = []
    seen_stems: dict[str, Path] = {}
    n_done = n_skip = 0
    for folder in folders:
        imgs = list_images(folder)
        print(f"{folder.name}: {len(imgs)} images")
        for src in imgs:
            stem = src.stem
            if stem in seen_stems:
                raise SystemExit(
                    f"Duplicate stem {stem!r}: {src} and {seen_stems[stem]}. "
                    "Rename one of them; stems must be unique across classes."
                )
            seen_stems[stem] = src
            dst = IMAGES / f"{stem}.jpg"
            if args.force or not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                resize_one(src, dst, args.max_side, args.quality)
                n_done += 1
            else:
                n_skip += 1
            rows.append(IndexRow(stem=stem, cls=folder.name, source=src.relative_to(ROOT).as_posix()))

    write_index(INDEX_CSV, rows)
    loose = list_images(RAW)
    if loose:
        print(f"note: {len(loose)} images sit directly in data/ and are not sorted into a class folder yet; they are ignored")
    print(f"resized {n_done}, up-to-date {n_skip}, total {len(rows)} -> {IMAGES}")
    print(f"index written to {INDEX_CSV}")
    stale = [p for p in list_images(IMAGES) if p.stem not in seen_stems]
    if stale:
        print(
            f"warning: {len(stale)} files in {IMAGES} have no source in a data/<class>/ folder "
            f"(e.g. {stale[0].name}); delete them if unwanted"
        )


if __name__ == "__main__":
    main()
