"""HTTP API for detecting objects in an uploaded image."""
from __future__ import annotations

import base64
import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.detector import Detector, jpeg_bytes

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
app = FastAPI(title="Vision Lab", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
_detector = None
_init_lock = threading.Lock()


def get_detector():
    global _detector
    if _detector is None:
        with _init_lock:
            if _detector is None:
                _detector = Detector(os.getenv("YOLO_WEIGHTS", "yolo11n.pt"))
    return _detector


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": _detector is not None}


@app.post("/api/detect")
def detect(file: UploadFile = File(...), confidence: float = Query(0.25, ge=0.05, le=0.95)):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 10 MB limit.")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Please upload a valid image.")
    height, width = frame.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "Image exceeds the 16 megapixel limit.")
    try:
        annotated, detections = get_detector().run(frame, confidence)
        encoded = base64.b64encode(jpeg_bytes(annotated)).decode("ascii")
    except Exception as exc:
        logging.exception("Model inference failed")
        raise HTTPException(503, "Model inference failed. Check server logs and model availability.") from exc
    return {
        "image_width": width,
        "image_height": height,
        "count": len(detections),
        "detections": detections,
        "annotated_image": "data:image/jpeg;base64," + encoded,
    }
