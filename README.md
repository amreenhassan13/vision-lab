# Vision Lab

An object detection demo built with **YOLO, OpenCV, and FastAPI**. Vision Lab brings pretrained computer vision models into a browser interface and a Python video pipeline for images, webcams, video files, and IP camera streams.

The browser sends image or webcam frames to a FastAPI endpoint and displays annotated detections. A separate OpenCV runner processes video sources and can optionally track objects across frames.

## Features

- **Image detection:** upload an image and view bounding boxes, labels, and confidence scores.
- **Browser webcam:** send webcam frames to the API and see annotated results.
- **Video and IP cameras:** run detection on a local camera, video file, or supported network stream.
- **Optional tracking:** assign object IDs across video frames using the Ultralytics tracker.
- **REST API:** return structured detection data and a JPEG-encoded annotated image.
- **Configurable inference:** adjust the confidence threshold and select compatible YOLO weights.

## Tech stack

| Area | Tools |
| --- | --- |
| Object detection and tracking | Ultralytics YOLO11n, Ultralytics tracking |
| Image and video processing | OpenCV, NumPy |
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |

## How it works

```text
Image / browser webcam  →  FastAPI  →  YOLO inference  →  JSON + annotated image
Video / camera stream   →  OpenCV   →  YOLO inference  →  Display / optional MP4
                                      └─ Optional object tracking
```

The default model is a **pretrained** YOLO11n model. The web app demonstrates inference and application integration. A separate pedestrian fine-tuning experiment is included; it uses existing annotations and does not include a database. Detection quality depends on the model's supported classes and the input conditions.

## Getting started

### Prerequisites

- Python **3.10–3.12** and pip
- An internet connection to install dependencies and download the model weights on first use
- A webcam for the live browser or camera demos; an accessible IP camera for network streams

The project can run on CPU. A compatible NVIDIA GPU and PyTorch/CUDA installation may improve inference speed.

### 1. Create an environment and install dependencies

Open a terminal in the project directory.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, call the environment's Python directly, for example: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use the same environment for the commands below.

### 2. Start the web app

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **<http://127.0.0.1:8000>**, choose an image or start the webcam, and adjust the confidence threshold. Grant camera permission if prompted. The first inference may take longer while Ultralytics downloads `yolo11n.pt`.

Interactive API documentation is available at **<http://127.0.0.1:8000/docs>**.

### 3. Try video or a camera stream

The video runner opens a desktop window. Press **Q** to quit.

```bash
# Local webcam (change the index if necessary)
python run_video.py --source 0

# Local video file, with optional annotated output
python run_video.py --source path/to/video.mp4 --save annotated.mp4

# IP camera stream (replace with your camera's URL)
python run_video.py --source "rtsp://camera-address/stream"
```

To enable tracking, install the additional tracker dependency and add `--track`:

```bash
python -m pip install lap
python run_video.py --source path/to/video.mp4 --track
```

Stream support depends on the camera, network, and OpenCV build. Tracking IDs are best-effort and can change when objects are obscured or leave the frame. Saved MP4 files do not preserve audio; they use the source's reported frame rate or a 20 FPS fallback.

## Pedestrian fine-tuning experiment

A separate YOLO11n checkpoint was fine-tuned on the Penn-Fudan pedestrian dataset. On 74 held-out Fudan images it reached **93.38% mAP@0.5**, below the pretrained baseline of **95.47%** on the same split. The checkpoint detects people only and is not the default model. See [the experiment report](training/RESULTS.md) for the complete comparison, limitations, and reproduction steps.

## API reference

### `POST /api/detect`

Accepts a multipart image in the `file` field. The optional `confidence` query parameter ranges from `0.05` to `0.95` and defaults to `0.25`. Uploads are limited to 10 MB and decoded images to 16 megapixels.

```bash
curl -X POST "http://127.0.0.1:8000/api/detect?confidence=0.3" \
  -F "file=@example.jpg" -o result.json
```

On Windows PowerShell, use `curl.exe` instead of `curl`. Example response, with the encoded image shortened:

```json
{
  "image_width": 640,
  "image_height": 480,
  "count": 1,
  "detections": [
    {
      "class_id": 0,
      "label": "person",
      "confidence": 0.91,
      "box_xyxy": [102.5, 45.2, 350.1, 455.8]
    }
  ],
  "annotated_image": "data:image/jpeg;base64,..."
}
```

Coordinates are `[x1, y1, x2, y2]` in image pixels. The response example illustrates the format; detections and scores vary by input.

### `GET /api/health`

Returns the server status and whether the model has been initialized. The model loads on the first detection request.

## Model configuration

The default weights, `yolo11n.pt`, are downloaded on first use and are not included in this repository. To use compatible local weights, set `YOLO_WEIGHTS` before starting the API:

```powershell
# Windows PowerShell
$env:YOLO_WEIGHTS = "C:\path\to\model.pt"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux
export YOLO_WEIGHTS=/path/to/model.pt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For the video runner, pass `--weights path/to/model.pt`.

## Project structure

```text
vision-lab/
├── app/
│   ├── detector.py       # Shared model loading and inference
│   └── main.py           # FastAPI routes
├── static/               # Browser interface
├── tests/                # API tests with mocked inference
├── run_video.py          # Video, webcam, and stream runner
├── requirements.txt
└── README.md
```

## Running tests

```bash
python -m unittest discover -s tests -v
```

The tests mock model inference and check API behavior. They do not download weights or measure detection accuracy.

## Troubleshooting

- **Model download fails:** check your connection or provide compatible local weights as described above.
- **Camera does not open:** grant browser and operating-system permissions, close other apps using the camera, or try a different camera index. Browser camera access requires localhost or HTTPS.
- **No detections:** lower the confidence threshold, improve lighting, or try a class supported by the pretrained model.
- **Tracking dependency error:** install `lap` in the active environment.
- **Slow inference:** try smaller input images or a compatible GPU setup. The browser sends one frame at a time, so its speed also depends on inference and network latency.

## Privacy and licensing

The browser sends images and webcam frames to the configured server. The examples bind the API to localhost; the demo does not implement authentication and should not be exposed publicly without additional safeguards. Avoid publishing camera credentials or private footage.

Review the [Ultralytics licensing terms](https://www.ultralytics.com/license) and the terms of any model weights or media you use. No license for this repository's own code has been specified.

