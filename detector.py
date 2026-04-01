from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import cv2
import numpy as np

from model_utils import ensure_model_files


CLASS_NAMES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


@dataclass
class Detection:
    label: str
    confidence: float
    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "label": self.label,
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
        }


class MobileNetSSDDetector:
    def __init__(self, confidence_threshold: float = 0.5, force_download: bool = False) -> None:
        self.confidence_threshold = confidence_threshold
        config_path, weights_path = ensure_model_files(force_download=force_download)
        self.net = cv2.dnn.readNetFromCaffe(str(config_path), str(weights_path))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=0.007843,
            size=(300, 300),
            mean=127.5,
        )

        self.net.setInput(blob)
        predictions = self.net.forward()
        detections: list[Detection] = []

        for index in range(predictions.shape[2]):
            confidence = float(predictions[0, 0, index, 2])
            if confidence < self.confidence_threshold:
                continue

            class_id = int(predictions[0, 0, index, 1])
            if not 0 <= class_id < len(CLASS_NAMES):
                continue

            box = predictions[0, 0, index, 3:7] * np.array([width, height, width, height])
            x1, y1, x2, y2 = box.astype("int")
            detections.append(
                Detection(
                    label=CLASS_NAMES[class_id],
                    confidence=round(confidence, 4),
                    class_id=class_id,
                    x1=max(0, x1),
                    y1=max(0, y1),
                    x2=min(width - 1, x2),
                    y2=min(height - 1, y2),
                )
            )

        return detections


def color_for_class(class_id: int) -> tuple[int, int, int]:
    blue = (class_id * 37) % 255
    green = (class_id * 67) % 255
    red = (class_id * 97) % 255
    return int(blue), int(green), int(red)


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    annotated_frame = frame.copy()

    for detection in detections:
        color = color_for_class(detection.class_id)
        cv2.rectangle(
            annotated_frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            color,
            2,
        )
        caption = f"{detection.label}: {detection.confidence:.2f}"
        text_origin_y = detection.y1 - 10 if detection.y1 > 20 else detection.y1 + 20
        cv2.putText(
            annotated_frame,
            caption,
            (detection.x1, text_origin_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    return annotated_frame
