"""Run detection or tracking on a local file, webcam, or camera stream."""
from __future__ import annotations

import argparse
import time

import cv2
from app.detector import Detector


def main():
    parser = argparse.ArgumentParser(description="Detect objects in video with YOLO and OpenCV")
    parser.add_argument("--source", default="0", help="Webcam index, video path, or IP camera URL")
    parser.add_argument("--weights", default="yolo11n.pt", help="YOLO weights path or model name")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--track", action="store_true", help="Track objects between frames (requires lap)")
    parser.add_argument("--save", metavar="PATH", help="Save annotated video to an MP4 file")
    args = parser.parse_args()
    if not 0.05 <= args.confidence <= 0.95:
        parser.error("--confidence must be between 0.05 and 0.95")
    source = int(args.source) if args.source.isdecimal() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Could not open video source. Check the path, camera, or network connection.")
    writer = None
    try:
        detector = Detector(args.weights)
        previous = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, detections = detector.run(frame, args.confidence, track=args.track)
            now = time.perf_counter()
            fps = 1 / max(now - previous, 1e-6)
            previous = now
            cv2.putText(annotated, f"{len(detections)} objects | {fps:.1f} FPS", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if args.save:
                if writer is None:
                    input_fps = cap.get(cv2.CAP_PROP_FPS)
                    if not 1 <= input_fps <= 120:
                        input_fps = 20.0
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), input_fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Could not open video output. Check the path and codec.")
                writer.write(annotated)
            cv2.imshow("Vision Lab - press Q to quit", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
