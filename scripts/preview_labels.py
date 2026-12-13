"""Draw the ground-truth labels of a YOLO dataset on random images (one contact sheet).

Use it to see what a dataset actually labels before training on it.

Example (from the project root):
    python scripts/preview_labels.py --data data/raw/defects/data.yaml --split valid --num 12

Output: outputs/label_preview/label_preview.jpg
Supports both bounding-box labels (5 values per line) and polygon labels (segmentation).
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeromind.config import OUTPUT_DIR, ensure_dirs  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THUMB_W, THUMB_H, COLS = 480, 360, 3


def class_color(class_id: int) -> tuple:
    rng = np.random.default_rng(class_id + 7)
    return tuple(int(v) for v in rng.integers(60, 255, size=3))


def draw_labels(image: np.ndarray, label_file: Path, names: list, stats: dict) -> np.ndarray:
    h, w = image.shape[:2]
    if not label_file.exists():
        stats["no_label_file"] += 1
        return image

    lines = [ln.split() for ln in label_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        stats["empty_label_file"] += 1

    for parts in lines:
        class_id = int(float(parts[0]))
        values = [float(v) for v in parts[1:]]
        color = class_color(class_id)
        name = names[class_id] if class_id < len(names) else "?"
        text = f"{class_id}:{name}"[:24]

        if len(values) == 4:  # bounding box: x_center, y_center, width, height
            stats["box_lines"] += 1
            xc, yc, bw, bh = values
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            anchor = (x1, max(y1 - 6, 14))
        elif len(values) >= 6 and len(values) % 2 == 0:  # polygon
            stats["polygon_lines"] += 1
            pts = np.array(values, dtype=np.float32).reshape(-1, 2) * [w, h]
            pts = pts.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [pts], isClosed=True, color=color, thickness=3)
            anchor = (int(pts[0, 0, 0]), max(int(pts[0, 0, 1]) - 6, 14))
        else:
            stats["unparsed_lines"] += 1
            continue

        cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroMind AI - dataset label preview")
    parser.add_argument("--data", required=True, help="Path to the dataset's data.yaml")
    parser.add_argument("--split", default="valid", help="Split folder name (train, valid, test)")
    parser.add_argument("--num", type=int, default=12, help="Number of random images")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_yaml = Path(args.data)
    root = data_yaml.parent
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]

    image_dir = root / args.split / "images"
    label_dir = root / args.split / "labels"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        raise SystemExit(f"No images found in {image_dir}")

    random.seed(args.seed)
    sample = random.sample(images, min(args.num, len(images)))

    stats = {"box_lines": 0, "polygon_lines": 0, "unparsed_lines": 0,
             "no_label_file": 0, "empty_label_file": 0}
    tiles = []
    for img_path in sample:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        image = draw_labels(image, label_dir / f"{img_path.stem}.txt", names, stats)
        tiles.append(cv2.resize(image, (THUMB_W, THUMB_H)))

    while len(tiles) % COLS:
        tiles.append(np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8))
    rows = [np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]
    sheet = np.vstack(rows)

    ensure_dirs()
    out_dir = OUTPUT_DIR / "label_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "label_preview.jpg"
    cv2.imwrite(str(out_path), sheet)

    print(f"Images shown   : {len(sample)} (split '{args.split}')")
    print(f"Label formats  : {stats}")
    print(f"Contact sheet  : {out_path}")


if __name__ == "__main__":
    main()
