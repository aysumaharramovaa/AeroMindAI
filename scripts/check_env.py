"""Quick sanity check: are all core libraries installed and importable?

Run from the project root:
    python scripts/check_env.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeromind.config import ensure_dirs, load_config  # noqa: E402

PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "cv2": "opencv-python",
    "ultralytics": "ultralytics",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
}


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    missing = []

    for module_name, pip_name in PACKAGES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"[OK]      {pip_name:<14} {version}")
        except ImportError:
            print(f"[MISSING] {pip_name}")
            missing.append(pip_name)

    ensure_dirs()
    config = load_config()
    print(f"[OK]      config loaded -> project: {config['project']['name']}")

    if missing:
        print(f"\nInstall missing packages: pip install {' '.join(missing)}")
        return 1

    print("\nEnvironment is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
