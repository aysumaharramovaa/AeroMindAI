"""Fine-tune YOLOv8 on an infrastructure-defect dataset (YOLO format).

Examples (from the project root):
    python scripts/train.py --data data/raw/corrosion/data.yaml --epochs 5 --imgsz 416 --fraction 0.1 --name corrosion   # quick test
    python scripts/train.py --data data/raw/corrosion/data.yaml --epochs 50 --name corrosion                          # full run

The best weights are copied to models/<name>_best.pt, so they can be used directly:
    python scripts/detect.py --source data/raw/some_image.jpg --model corrosion_best.pt
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO  # noqa: E402

from aeromind.config import MODELS_DIR, ensure_dirs  # noqa: E402
from aeromind.dataset import prepare_data_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AeroMind AI - defect model training")
    parser.add_argument("--data", required=True, help="Path to the dataset's data.yaml")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Pretrained weights to start from")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fraction", type=float, default=1.0, help="Use only this fraction of the training set (e.g. 0.1 for a quick test)")
    parser.add_argument("--device", default=None, help="e.g. 0 for the first GPU, or cpu")
    parser.add_argument("--name", default="defects", help="Run name and output weights prefix")
    return parser.parse_args()


def describe_device(device) -> None:
    try:
        import torch

        if device is None:
            if torch.cuda.is_available():
                print(f"Training device: GPU ({torch.cuda.get_device_name(0)})")
            else:
                print("Training device: CPU (no CUDA GPU found) - expect slow training.")
                print("Tip: use --epochs 5 --imgsz 416 for a quick test, or train on Google Colab.")
        else:
            print(f"Training device: {device}")
    except ImportError:
        print("PyTorch not found.")


def main() -> None:
    args = parse_args()
    ensure_dirs()

    data_yaml = prepare_data_yaml(Path(args.data))
    print(f"Using dataset config: {data_yaml}")
    describe_device(args.device)

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        fraction=args.fraction,
        device=args.device,
        project=str(MODELS_DIR / "runs"),
        name=args.name,
        exist_ok=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Training finished but best.pt was not found in {best.parent}")

    target = MODELS_DIR / f"{args.name}_best.pt"
    shutil.copy(best, target)

    metrics = YOLO(str(target)).val(data=str(data_yaml), device=args.device, verbose=False)
    print("\n=== Validation results ===")
    print(f"Precision : {metrics.box.mp:.3f}")
    print(f"Recall    : {metrics.box.mr:.3f}")
    print(f"mAP@0.5   : {metrics.box.map50:.3f}")
    print(f"mAP@0.5:95: {metrics.box.map:.3f}")
    print(f"\nBest weights : {target}")
    print(f"Training logs and plots: {Path(results.save_dir)}")


if __name__ == "__main__":
    main()
