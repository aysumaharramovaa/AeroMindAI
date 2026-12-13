"""Merge all classes of a YOLO dataset into ONE class and convert every label to a box.

Why: some datasets have meaningless class names (e.g. '1', '10', '14') and mix bounding-box
labels with polygon labels. Mixed label files can be misread during YOLO training, so this
script writes a clean copy where every label line is: <class 0> x_center y_center width height.

Example (from the project root):
    python scripts/merge_classes.py --data data/raw/defects/data.yaml --out data/raw/corrosion --name corrosion

The original dataset is not modified. Use --link to hard-link images instead of copying them
(saves disk space; works when both folders are on the same drive).
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_CANDIDATES = {
    "train": ["train"],
    "valid": ["valid", "val", "validation"],
    "test": ["test"],
}
MIN_SIDE = 0.002  # skip boxes thinner than 0.2% of the image


def convert_line(parts: list):
    """Return (xc, yc, w, h) normalised to 0..1, or None if the line is unusable."""
    try:
        values = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(values) == 4:  # bounding box: xc, yc, w, h
        xc, yc, w, h = values
        x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
    elif len(values) >= 6 and len(values) % 2 == 0:  # polygon: x1 y1 x2 y2 ...
        xs, ys = values[0::2], values[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    else:
        return None

    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
    w, h = x2 - x1, y2 - y1
    if w < MIN_SIDE or h < MIN_SIDE:
        return None
    return (x1 + w / 2, y1 + h / 2, w, h)


def place_image(src: Path, dst: Path, link: bool) -> None:
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # fall back to a normal copy
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroMind AI - merge dataset classes")
    parser.add_argument("--data", required=True, help="Path to the source data.yaml")
    parser.add_argument("--out", required=True, help="Output dataset folder")
    parser.add_argument("--name", default="corrosion", help="Name of the single merged class")
    parser.add_argument("--link", action="store_true", help="Hard-link images instead of copying")
    args = parser.parse_args()

    src_root = Path(args.data).parent
    out_root = Path(args.out)
    if out_root.resolve() == src_root.resolve():
        raise SystemExit("--out must be a different folder than the source dataset")

    totals = {"images": 0, "boxes": 0, "skipped_lines": 0, "images_without_objects": 0}
    written_splits = {}

    for split, candidates in SPLIT_CANDIDATES.items():
        folder = next((c for c in candidates if (src_root / c / "images").is_dir()), None)
        if folder is None:
            continue

        img_out = out_root / folder / "images"
        lbl_out = out_root / folder / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        images = [p for p in (src_root / folder / "images").iterdir() if p.suffix.lower() in IMAGE_EXT]
        for i, img in enumerate(images, 1):
            place_image(img, img_out / img.name, args.link)

            label_src = src_root / folder / "labels" / f"{img.stem}.txt"
            out_lines = []
            if label_src.exists():
                for line in label_src.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    box = convert_line(parts)
                    if box is None:
                        totals["skipped_lines"] += 1
                        continue
                    out_lines.append("0 {:.6f} {:.6f} {:.6f} {:.6f}".format(*box))

            (lbl_out / f"{img.stem}.txt").write_text("\n".join(out_lines), encoding="utf-8")
            totals["images"] += 1
            totals["boxes"] += len(out_lines)
            if not out_lines:
                totals["images_without_objects"] += 1

            if i % 2000 == 0:
                print(f"[{split}] {i}/{len(images)} images...")

        written_splits[split] = folder
        print(f"[{split}] done: {len(images)} images")

    if "train" not in written_splits or "valid" not in written_splits:
        raise SystemExit("Source dataset needs train and valid (or val) folders with images/")

    cfg = {
        "path": out_root.resolve().as_posix(),
        "train": f"{written_splits['train']}/images",
        "val": f"{written_splits['valid']}/images",
        "names": {0: args.name},
    }
    if "test" in written_splits:
        cfg["test"] = f"{written_splits['test']}/images"
    with open(out_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print("\nImages written          :", totals["images"])
    print("Boxes written           :", totals["boxes"])
    print("Skipped (unusable) lines:", totals["skipped_lines"])
    print("Images without objects  :", totals["images_without_objects"])
    print(f"New dataset config      : {out_root / 'data.yaml'}")

    # Roboflow augmentations share a source name before '.rf.' - a rough leakage check.
    def sources(split_folder):
        d = out_root / split_folder / "images"
        return {p.name.split(".rf.")[0] for p in d.iterdir()} if d.is_dir() else set()

    train_src, val_src = sources(written_splits["train"]), sources(written_splits["valid"])
    if val_src:
        shared = len(train_src & val_src)
        print(f"\nValidation names that also appear in train: {shared} of {len(val_src)}")
        if shared > 0.2 * len(val_src):
            print("WARNING: many validation images may be augmented copies of training images,")
            print("so validation scores can be too optimistic. Names can also match by coincidence")
            print("(sequential numbering), so check a few pairs by eye before drawing conclusions.")


if __name__ == "__main__":
    main()
