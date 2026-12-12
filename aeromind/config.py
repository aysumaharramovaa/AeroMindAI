"""Central place for project paths and configuration loading."""

from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"


def ensure_dirs() -> None:
    """Create the working directories if they do not exist yet."""
    for path in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load the YAML configuration file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
