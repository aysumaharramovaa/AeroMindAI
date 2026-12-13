"""Helpers for working with YOLO-format datasets (e.g. downloaded from Roboflow Universe)."""

from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Split folder names used by common exporters. The first one that exists wins.
SPLIT_CANDIDATES = {
    "train": ["train"],
    "val": ["valid", "val", "validation"],
    "test": ["test"],
}


def _find_split(root: Path, names: list):
    for name in names:
        if (root / name / "images").is_dir():
            return name
    return None


def _class_names(cfg: dict) -> list:
    names = cfg.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def inspect_dataset(data_yaml: Path) -> dict:
    """Read a dataset's data.yaml and return a summary (splits, image/label counts, classes)."""
    data_yaml = Path(data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    root = data_yaml.parent
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    class_names = _class_names(cfg)
    summary = {"root": root, "class_names": class_names, "splits": {}}

    for split, candidates in SPLIT_CANDIDATES.items():
        folder = _find_split(root, candidates)
        if folder is None:
            continue

        images = [p for p in (root / folder / "images").iterdir() if p.suffix.lower() in IMAGE_EXT]
        label_dir = root / folder / "labels"
        labels = list(label_dir.glob("*.txt")) if label_dir.is_dir() else []

        class_counts = Counter()
        for label_file in labels:
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    class_counts[int(float(parts[0]))] += 1

        summary["splits"][split] = {
            "folder": folder,
            "images": len(images),
            "labels": len(labels),
            "objects_per_class": {
                (class_names[i] if i < len(class_names) else str(i)): n
                for i, n in sorted(class_counts.items())
            },
        }

    return summary


def prepare_data_yaml(data_yaml: Path) -> Path:
    """Write a data_aeromind.yaml with an absolute root path and correct split folders.

    Roboflow exports often contain relative paths such as ../train/images that break when
    training from another directory. This writes a clean copy next to the original file.
    """
    summary = inspect_dataset(data_yaml)
    splits = summary["splits"]

    if "train" not in splits:
        raise ValueError("No train/images folder found next to data.yaml")
    if "val" not in splits:
        raise ValueError("No valid/ (or val/) images folder found next to data.yaml")

    cfg = {
        "path": summary["root"].resolve().as_posix(),
        "train": f"{splits['train']['folder']}/images",
        "val": f"{splits['val']['folder']}/images",
        "names": {i: name for i, name in enumerate(summary["class_names"])},
    }
    if "test" in splits:
        cfg["test"] = f"{splits['test']['folder']}/images"

    out_path = summary["root"] / "data_aeromind.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out_path
