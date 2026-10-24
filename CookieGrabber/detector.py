"""
detector.py - finds cookies in the wrist camera image.

This file only does vision: open camera -> grab a frame -> run YOLO -> return boxes.
It knows nothing about the arm. Later, the arm code will import CookieDetector from here.
"""

from dataclasses import dataclass

import cv2
from ultralytics import YOLO


@dataclass
class Detection:
    """One cookie the model found. Coordinates are pixels, (0, 0) is the top-left corner."""

    x1: float  # left edge
    y1: float  # top edge
    x2: float  # right edge
    y2: float  # bottom edge
    confidence: float  # 0..1, how sure the model is

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def size(self) -> float:
        """The larger side of the box. A round cookie seen at an angle looks like an oval,
        but its longest side still matches the real diameter, so this is what we use
        later for the distance estimate."""
        return max(self.width, self.height)

    def touches_edge(self, frame_w: int, frame_h: int, margin: int = 5) -> bool:
        """True if the box is cut off by the image border. Then its size is wrong
        (part of the cookie is outside the picture), so don't trust it for distance."""
        return (
            self.x1 <= margin
            or self.y1 <= margin
            or self.x2 >= frame_w - margin
            or self.y2 >= frame_h - margin
        )


class CookieDetector:
    def __init__(self, model_path, camera_index: int = 2, min_confidence: float = 0.5):
        # Load the trained model (best.pt). The first call to it is slow, the rest are fast.
        self.model = YOLO(str(model_path))
        self.min_confidence = min_confidence

        # Open the camera. CAP_DSHOW = use DirectShow, which opens USB cameras on Windows
        # faster and more reliably than the default.
        self.camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            raise RuntimeError(
                f"Could not open camera {camera_index}. "
                "Try another CAMERA_INDEX (0, 1, 2...) and check the USB cable."
            )

    def detect(self, frame) -> list[Detection]:
        """Run YOLO on one image and return every cookie found."""
        # The model returns a list with one result per image. We pass one image -> take [0].
        result = self.model(frame, conf=self.min_confidence, verbose=False)[0]

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()  # box corners in pixels
            detections.append(Detection(x1, y1, x2, y2, float(box.conf[0])))
        return detections

    def read(self):
        """Grab the newest camera frame and detect cookies in it.
        Returns (frame, detections). frame is None if the camera failed."""
        ok, frame = self.camera.read()
        if not ok:
            return None, []
        return frame, self.detect(frame)

    @staticmethod
    def pick_target(detections: list[Detection]) -> Detection | None:
        """Choose which cookie to go for: the biggest box, which is usually the closest one.
        Same idea as locking onto one target with the drone."""
        if not detections:
            return None
        return max(detections, key=lambda d: d.size)

    def close(self):
        self.camera.release()
