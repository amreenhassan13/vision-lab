# Vision Lab: YOLO11n Pedestrian Fine-Tuning Results

## Result

A YOLO11n detector was fine-tuned for pedestrian detection and evaluated against its pretrained baseline. On the held-out Fudan images, the fine-tuned checkpoint achieved **93.38% mAP@0.5** and **70.13% mAP@0.5:0.95**. The pretrained baseline scored higher on both mAP measures, so this experiment does not demonstrate an improvement over the baseline.

## Dataset and split

- Dataset: [Penn-Fudan Database for Pedestrian Detection and Segmentation](https://www.cis.upenn.edu/~jshi/ped_html/), by Wang, Shi, Song and Shen.
- The archive used for this run was obtained from [this mirror](https://huggingface.co/datasets/harrylee1900/DistrictCode/resolve/main/PennFudanPed.zip) after the original server responded slowly. Its SHA-256 is `9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2`.
- Existing bounding-box annotations were converted to normalized YOLO format. The images and their original annotations were not created or manually annotated during this experiment.
- The original dataset's 96 Penn images were split, with seed 42, into 80 training images and 16 validation images. All 74 Fudan images were held out for the final test.

| Split | Images | Annotated people |
| --- | ---: | ---: |
| Train: Penn | 80 | 223 |
| Validation: Penn | 16 | 40 |
| Test: Fudan | 74 | 160 |

The dataset provider describes the original collection as having 345 pedestrians; the annotation files in the downloaded archive contained 423 boxes, which were checked and converted for this run. The source page does not specify a redistribution license, so the dataset images are not included here.

## Training configuration

- Starting model: official pretrained YOLO11n, with its person class adapted to a one-class model.
- Framework: Ultralytics 8.4.233 and PyTorch 2.14.0+cu126, Python 3.14.8.
- Hardware: Intel Core i5-1135G7 CPU; CUDA was not used.
- Training: 8 epochs, 320-pixel input, batch size 4, seed 42; Ultralytics selected AdamW automatically.
- Checkpoint: the best model selected using the 16-image Penn validation split. Training took approximately 5 minutes 38 seconds.
- Evaluation: both models used the same 74-image held-out Fudan split at 320 pixels. The baseline was filtered to its person class. Ultralytics evaluated mAP over confidence thresholds; precision and recall are reported at its selected F1 operating point, which may differ between models.

## Held-out test results

| Metric | Pretrained YOLO11n | Fine-tuned YOLO11n | Change |
| --- | ---: | ---: | ---: |
| Precision | 87.84% | 89.45% | +1.61 percentage points |
| Recall | 92.50% | 90.12% | -2.38 percentage points |
| mAP@0.5 | 95.47% | 93.38% | -2.09 percentage points |
| mAP@0.5:0.95 | 83.42% | 70.13% | -13.29 percentage points |

mAP@0.5 measures average precision using a 0.5 intersection-over-union threshold. mAP@0.5:0.95 averages across stricter overlap thresholds. Higher is better for both.

The fine-tuned model detected two people in one held-out image when loaded through Vision Lab's `Detector`. The published baseline and fine-tuned scores are aggregate test results, not webcam results or production benchmarks.

## Interpretation and limitations

The fine-tuned checkpoint had higher reported precision but lower recall and mAP on this test set. Its larger drop in mAP@0.5:0.95 suggests less precise boxes at stricter overlap thresholds in this experiment. Keep the general pretrained model as the default; this checkpoint detects **people only**, not all 80 original COCO classes.

This is a small experiment, not a production-grade evaluation. Images within each campus split can depict related scenes, the annotations omit some small or severely occluded people, and any overlap with the pretrained model's original training data is unknown. The 74-image Fudan set covers one dataset and cannot establish performance across cameras, lighting conditions, or locations. No real-time speed benchmark or GPU training was performed.

## Files and reproduction

- `weights/penn-fudan-yolo11n.pt`: fine-tuned checkpoint. SHA-256: `e4ed952e2d5011b2130b79967eeab1b1982b7f6e352f5b3d2d1ce7379f1d2c51`.
- `training/dataset_manifest.json`: exact filenames, split seed, counts, and archive hash.
- `training/epoch_metrics.csv`: per-epoch training and validation metrics.
- `training/test_metrics.json`: full-precision aggregate results.
- `training/prepare_pennfudan.py` and `training/run_experiment.py`: dataset preparation and training/evaluation scripts.

From the project root, after installing the dependencies described in the main README:

```powershell
python training/prepare_pennfudan.py --archive data/PennFudanPed.zip --out data/penn_fudan
python training/run_experiment.py --data data/penn_fudan/dataset.yaml --weights path/to/yolo11n.pt --output runs/penn_fudan_experiment --epochs 8 --imgsz 320 --batch 4 --device cpu
```

The preparation script downloads the original dataset if the archive is absent. Download the official `yolo11n.pt` weights separately or obtain them through Ultralytics before running the experiment. The scripts do not guarantee bit-for-bit identical results across machines or software versions.

To use the included one-class checkpoint with the API on CPU:

```powershell
$env:YOLO_WEIGHTS = (Resolve-Path .\weights\penn-fudan-yolo11n.pt).Path
$env:CUDA_VISIBLE_DEVICES = "-1"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For the video runner, use `python run_video.py --source 0 --weights weights/penn-fudan-yolo11n.pt` after setting `CUDA_VISIBLE_DEVICES` as above. The current project's dependency and Ultralytics license terms apply; review them before redistribution.
