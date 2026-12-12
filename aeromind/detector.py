"""YOLOv8 object detector wrapper used across the AeroMind AI pipeline."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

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

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
        }


def _resolve_model(model: str) -> str:
    """Use a local copy from models/ if it exists, otherwise let Ultralytics download it."""
    local = MODELS_DIR / model
    return str(local) if local.exists() else model


class ObjectDetector:
    """Thin wrapper around YOLOv8 that returns clean Detection objects."""

    def __init__(self, model=None, conf=None, iou=None, imgsz=None):
        cfg = load_config()["detection"]
        self.model_name = model or cfg["model"]
        self.conf = conf if conf is not None else cfg["conf_threshold"]
        self.iou = iou if iou is not None else cfg["iou_threshold"]
        self.imgsz = imgsz or cfg["image_size"]
        self.model = YOLO(_resolve_model(self.model_name))

    def detect(self, frame: np.ndarray):
        """Run detection on one BGR frame (as read by OpenCV).

        Returns:
            (detections, annotated_frame)
        """
        result = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )[0]

        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=result.names[class_id],
                    confidence=round(float(box.conf[0]), 3),
                    bbox=[round(float(v), 1) for v in box.xyxy[0].tolist()],
                )
            )

        return detections, result.plot()


def count_classes(detections) -> dict:
    """Count detections per class name, e.g. {'car': 4, 'person': 2}."""
    return dict(Counter(d.class_name for d in detections))
