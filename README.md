# Object Detection on Custom Images

This project uses OpenCV's DNN module with a pre-trained MobileNet-SSD model to detect common objects in:

- Custom images
- Video files
- Live webcam streams

It produces annotated output and a JSON report with label counts and detection details.

## Features

- Automatic model download on first run
- Object detection on images, videos, and webcam input
- Real-time webcam inference with bounding boxes
- Label-based reporting in JSON format
- Optional saving of annotated images and videos

## Tech Stack

- Python
- OpenCV
- Pre-trained MobileNet-SSD (Caffe)

## Supported Classes

The bundled pre-trained model recognizes Pascal VOC classes:

`aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor`

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Detect objects in an image

```bash
python app.py --source sample.jpg --output outputs/annotated_sample.jpg
```

### 2. Detect objects in a video

```bash
python app.py --source sample.mp4 --output outputs/annotated_video.mp4
```

### 3. Real-time webcam detection

```bash
python app.py --source 0
```

Press `q` to stop the live window.

### 4. Run without a display window

```bash
python app.py --source sample.mp4 --no-display --output outputs/annotated_video.mp4
```

### 5. Download model files only

```bash
python app.py --download-only
```

## Report Format

Each run creates a JSON report in `outputs/` unless you provide `--report`.

Example:

```json
{
  "mode": "image",
  "source": "sample.jpg",
  "summary": {
    "person": 2,
    "dog": 1
  }
}
```

## Notes

- The model is pre-trained, so it detects only the supported classes listed above.
- For video and webcam sources, the label counts are accumulated across frames, not deduplicated into unique tracked objects.
- If you want custom object classes, the next step would be training or fine-tuning a detector on your own dataset.
