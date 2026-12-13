"""Inspect a YOLO-format dataset before training.

Example:
    python scripts/check_dataset.py --data data/raw/defects/data.yaml

Prints the classes, the number of images/labels per split and the number of labeled
objects per class (to spot missing labels or heavy class imbalance).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeromind.dataset import inspect_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroMind AI - dataset check")
    parser.add_argument("--data", required=True, help="Path to the dataset's data.yaml")
    args = parser.parse_args()

    summary = inspect_dataset(Path(args.data))
    print(f"Dataset root : {summary['root']}")
    print(f"Classes ({len(summary['class_names'])}) : {summary['class_names']}\n")

    if not summary["splits"]:
        raise SystemExit("No train/valid/test folders with an images/ subfolder were found.")

    for split, info in summary["splits"].items():
        print(f"[{split}] folder='{info['folder']}'  images={info['images']}  labels={info['labels']}")
        print(f"        objects per class: {info['objects_per_class'] or 'none'}")
        if info["images"] != info["labels"]:
            print("        WARNING: images and label files do not match "
                  "(images without labels count as background).")

    if "train" not in summary["splits"] or "val" not in summary["splits"]:
        raise SystemExit("\nA train and a valid (or val) split are required for training.")
    print("\nDataset looks usable. Next: python scripts/train.py --data <data.yaml>")


if __name__ == "__main__":
    main()
