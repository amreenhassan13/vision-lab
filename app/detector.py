"""Model loading and image inference shared by the API and video runner."""
from __future__ import annotations

import threading
import cv2
import numpy as np


class Detector:
    def __init__(self, weights: str = "yolo11n.pt") -> None:
        # Lazy import keeps the server importable before weights are loaded.
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.lock = threading.Lock()

    def run(self, frame: np.ndarray, confidence: float = 0.25, track: bool = False):
        # Ultralytics models maintain state; serialize access for concurrent requests.
        with self.lock:
            if track:
                result = self.model.track(frame, conf=confidence, persist=True, verbose=False)[0]
            else:
                result = self.model.predict(frame, conf=confidence, verbose=False)[0]
            annotated = result.plot()
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls.item())
                    item = {
                        "class_id": class_id,
                        "label": result.names[class_id],
                        "confidence": round(float(box.conf.item()), 4),
                        "box_xyxy": [round(float(n), 1) for n in box.xyxy[0].tolist()],
                    }
                    if box.id is not None:
                        item["track_id"] = int(box.id.item())
                    detections.append(item)
        return annotated, detections


def jpeg_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the image.")
    return encoded.tobytes()
