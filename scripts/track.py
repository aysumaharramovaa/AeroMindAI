"""Track objects in a video with YOLOv8 + ByteTrack.

Every object gets a persistent ID, a movement trail is drawn on the video, and a JSON
report with per-object track summaries and unique object counts is saved.

Examples (from the project root):
    python scripts/track.py --source data/raw/traffic.mp4
    python scripts/track.py --source data/raw/traffic.mp4 --max-frames 200 --show

Results are saved to outputs/tracking/:
    <name>_tracked.mp4    annotated video with IDs and trails
    <name>_tracks.json    unique object counts, track summaries, per-frame results
"""

import argparse
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aeromind.config import OUTPUT_DIR, ensure_dirs, load_config  # noqa: E402
from aeromind.detector import ObjectDetector  # noqa: E402

COLORS = [
    (0, 200, 255), (0, 255, 120), (255, 120, 0), (255, 0, 160),
    (160, 255, 0), (0, 120, 255), (200, 0, 255), (255, 220, 0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AeroMind AI - YOLOv8 + ByteTrack tracking")
    parser.add_argument("--source", required=True, help="Path to a video")
    parser.add_argument("--model", default=None, help="Model weights (default: from config)")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--trail", type=int, default=None, help="Trail length in frames")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--show", action="store_true", help="Show a live preview (press q to quit)")
    return parser.parse_args()


def draw_trail(frame: np.ndarray, points: deque, track_id: int) -> None:
    if len(points) < 2:
        return
    color = COLORS[track_id % len(COLORS)]
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Source not found: {source}")

    ensure_dirs()
    out_dir = OUTPUT_DIR / "tracking"
    out_dir.mkdir(parents=True, exist_ok=True)
    trail_length = args.trail or load_config().get("tracking", {}).get("trail_length", 30)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_path = out_dir / f"{source.stem}_tracked.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    detector = ObjectDetector(model=args.model, conf=args.conf)

    trails = defaultdict(lambda: deque(maxlen=trail_length))
    stats = {}
    frames = []
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames is not None and index >= args.max_frames):
            break

        detections, annotated = detector.track(frame)

        for det in detections:
            if det.track_id is None:
                continue
            tid = det.track_id
            cx, cy = det.center
            trails[tid].append((int(cx), int(cy)))
            draw_trail(annotated, trails[tid], tid)

            info = stats.setdefault(
                tid,
                {"classes": Counter(), "first_frame": index, "frames_seen": 0, "conf_sum": 0.0},
            )
            info["classes"][det.class_name] += 1
            info["last_frame"] = index
            info["frames_seen"] += 1
            info["conf_sum"] += det.confidence

        writer.write(annotated)
        frames.append({"frame": index, "detections": [d.to_dict() for d in detections]})

        if args.show:
            cv2.imshow("AeroMind AI - tracking", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        index += 1
        if index % 30 == 0:
            print(f"Processed {index} frames...")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    tracks = []
    for tid, info in sorted(stats.items()):
        tracks.append(
            {
                "track_id": tid,
                "class_name": info["classes"].most_common(1)[0][0],
                "first_frame": info["first_frame"],
                "last_frame": info["last_frame"],
                "frames_seen": info["frames_seen"],
                "duration_sec": round(info["frames_seen"] / fps, 2),
                "avg_confidence": round(info["conf_sum"] / info["frames_seen"], 3),
            }
        )

    unique_objects = dict(Counter(t["class_name"] for t in tracks))
    report = {
        "source": str(source),
        "model": detector.model_name,
        "tracker": detector.tracker,
        "fps": fps,
        "frames_processed": len(frames),
        "unique_objects": unique_objects,
        "tracks": tracks,
        "frames": frames,
    }

    json_path = out_dir / f"{source.stem}_tracks.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nFrames processed : {len(frames)}")
    print(f"Unique objects   : {unique_objects or 'none'}")
    print(f"Annotated video  : {video_path}")
    print(f"JSON report      : {json_path}")


if __name__ == "__main__":
    main()
