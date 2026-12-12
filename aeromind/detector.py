"""YOLOv8 object detector and ByteTrack tracker wrapper used across the AeroMind AI pipeline."""

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO

from aeromind.config import MODELS_DIR, load_config


@dataclass
class Detection:
    """A single detected object in one frame."""

    class_id: int
    class_name: str
    confidence: float
    bbox: list  # [x1, y1, x2, y2] in pixels
    track_id: Optional[int] = None  # filled in when tracking is used

    def to_dict(self) -> dict:
        data = {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
        }
        if self.track_id is not None:
            data["track_id"] = self.track_id
        return data

    @property
    def center(self) -> tuple:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def _resolve_model(model: str) -> str:
    """Use a local copy from models/ if it exists, otherwise let Ultralytics download it."""
    local = MODELS_DIR / model
    return str(local) if local.exists() else model


class ObjectDetector:
    """Thin wrapper around YOLOv8 that returns clean Detection objects."""

    def __init__(self, model=None, conf=None, iou=None, imgsz=None):
        config = load_config()
        cfg = config["detection"]
        self.model_name = model or cfg["model"]
        self.conf = conf if conf is not None else cfg["conf_threshold"]
        self.iou = iou if iou is not None else cfg["iou_threshold"]
        self.imgsz = imgsz or cfg["image_size"]
        self.tracker = config.get("tracking", {}).get("tracker", "bytetrack.yaml")
        self.model = YOLO(_resolve_model(self.model_name))

    def _parse(self, result):
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            track_id = int(box.id[0]) if getattr(box, "id", None) is not None else None
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=result.names[class_id],
                    confidence=round(float(box.conf[0]), 3),
                    bbox=[round(float(v), 1) for v in box.xyxy[0].tolist()],
                    track_id=track_id,
                )
            )
        return detections, result.plot()

    def detect(self, frame: np.ndarray):
        """Run detection on one BGR frame (as read by OpenCV).

        Returns:
            (detections, annotated_frame)
        """
        result = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False
        )[0]
        return self._parse(result)

    def track(self, frame: np.ndarray):
        """Detect and track objects across consecutive video frames (ByteTrack).

        Call this once per frame, in order. Every Detection gets a stable `track_id`.

        Returns:
            (detections, annotated_frame)
        """
        result = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )[0]
        return self._parse(result)


def count_classes(detections) -> dict:
    """Count detections per class name, e.g. {'car': 4, 'person': 2}."""
    return dict(Counter(d.class_name for d in detections))
