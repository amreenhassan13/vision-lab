"""Run a pretrained baseline, train YOLO11n, and evaluate on a held-out split."""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "metrics.json").exists():
        raise SystemExit("metrics.json already exists; choose a new output directory.")
    torch.set_num_threads(4)
    common = dict(data=str(args.data.resolve()), split="test", imgsz=args.imgsz,
                  batch=args.batch, device=args.device, workers=0, plots=False,
                  classes=[0], conf=0.001, iou=0.7, project=str(root), exist_ok=False)
    def metrics(m):
        return {"precision": float(m.box.mp), "recall": float(m.box.mr),
                "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}
    result = {"dataset": str(args.data.resolve()), "epochs": args.epochs,
              "imgsz": args.imgsz, "batch": args.batch, "device": args.device,
              "seed": args.seed, "torch": torch.__version__,
              "ultralytics": ultralytics.__version__, "python": platform.python_version()}
    start = time.monotonic()
    print("EVALUATING PRETRAINED BASELINE", flush=True)
    result["baseline_test"] = metrics(YOLO(str(args.weights.resolve())).val(name="baseline_test", **common))
    result["baseline_seconds"] = round(time.monotonic() - start, 2)
    start = time.monotonic()
    print("FINE-TUNING MODEL", flush=True)
    model = YOLO(str(args.weights.resolve()))
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, workers=0, seed=args.seed,
                deterministic=True, plots=False, project=str(root), name="finetune",
                exist_ok=False, pretrained=True, verbose=True)
    result["training_seconds"] = round(time.monotonic() - start, 2)
    best = root / "finetune" / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training did not produce {best}")
    print("EVALUATING FINE-TUNED MODEL ON HELD-OUT TEST SET", flush=True)
    start = time.monotonic()
    result["finetuned_test"] = metrics(YOLO(str(best)).val(name="finetuned_test", **common))
    result["finetuned_test_seconds"] = round(time.monotonic() - start, 2)
    result["best_weights"] = str(best)
    (root / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("FINAL_METRICS " + json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
