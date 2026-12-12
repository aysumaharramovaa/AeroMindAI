"""Run YOLOv8 object detection on an image or a video.

Examples (from the project root):
    python scripts/detect.py --source data/raw/bus.jpg
    python scripts/detect.py --source data/raw/traffic.mp4 --conf 0.3
    python scripts/detect.py --source data/raw/traffic.mp4 --max-frames 100 --show

Results are saved to outputs/detections/:
    <name>_detected.<ext>   annotated image or video
    <name>_detections.json  bounding boxes, classes, confidences and class counts
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeromind.config import OUTPUT_DIR, ensure_dirs  # noqa: E402
from aeromind.detector import ObjectDetector  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AeroMind AI - YOLOv8 detection")
    parser.add_argument("--source", required=True, help="Path to an image or a video")
    parser.add_argument("--model", default=None, help="Model weights (default: from config)")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N video frames")
    parser.add_argument("--show", action="store_true", help="Show a live preview (press q to quit)")
    return parser.parse_args()


def process_image(detector, source: Path, out_path: Path, show: bool) -> list:
    frame = cv2.imread(str(source))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {source}")

    detections, annotated = detector.detect(frame)
    cv2.imwrite(str(out_path), annotated)

    if show:
        cv2.imshow("AeroMind AI - detection", annotated)
        cv2.waitKey(0)

    return [{"frame": 0, "detections": [d.to_dict() for d in detections]}]


def process_video(detector, source: Path, out_path: Path, max_frames, show: bool) -> list:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    frames = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and index >= max_frames):
            break

        detections, annotated = detector.detect(frame)
        writer.write(annotated)
        frames.append({"frame": index, "detections": [d.to_dict() for d in detections]})

        if show:
            cv2.imshow("AeroMind AI - detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        index += 1
        if index % 30 == 0:
            print(f"Processed {index} frames...")

    cap.release()
    writer.release()
    return frames


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Source not found: {source}")

    ensure_dirs()
    out_dir = OUTPUT_DIR / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = ObjectDetector(model=args.model, conf=args.conf)
    ext = source.suffix.lower()

    if ext in IMAGE_EXT:
        out_path = out_dir / f"{source.stem}_detected{ext}"
        frames = process_image(detector, source, out_path, args.show)
        media_type = "image"
    elif ext in VIDEO_EXT:
        out_path = out_dir / f"{source.stem}_detected.mp4"
        frames = process_video(detector, source, out_path, args.max_frames, args.show)
        media_type = "video"
    else:
        raise SystemExit(f"Unsupported file type: {ext}")

    cv2.destroyAllWindows()

    class_counts = Counter(
        det["class_name"] for frame in frames for det in frame["detections"]
    )
    report = {
        "source": str(source),
        "type": media_type,
        "model": detector.model_name,
        "frames_processed": len(frames),
        "class_counts": dict(class_counts),
        "frames": frames,
    }

    json_path = out_dir / f"{source.stem}_detections.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nFrames processed : {len(frames)}")
    print(f"Detections       : {dict(class_counts) or 'none'}")
    print(f"Annotated output : {out_path}")
    print(f"JSON report      : {json_path}")


if __name__ == "__main__":
    main()
