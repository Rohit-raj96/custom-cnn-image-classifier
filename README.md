# Object Detection on Custom Images

This project performs object detection on images, video files, and webcam streams with OpenCV's DNN module and a pre-trained MobileNet-SSD model. The application draws bounding boxes around detected objects, saves optional annotated output, and writes a JSON report summarizing the run.

## What the project does

- Runs object detection on a single image, a video file, or a live webcam feed
- Downloads the required MobileNet-SSD model files automatically on first use
- Saves an annotated image or video when `--output` is provided
- Generates a JSON report with detection counts and detailed bounding-box data
- Supports headless execution with `--no-display` for non-GUI environments

## Project layout

```text
.
|-- app.py            # CLI entrypoint and runtime workflow
|-- detector.py       # MobileNet-SSD inference and drawing helpers
|-- model_utils.py    # Model download and verification utilities
|-- requirements.txt  # Python dependencies
`-- outputs/          # Generated reports and annotated files
```

## Supported classes

The bundled MobileNet-SSD model detects these Pascal VOC labels:

`aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor`

## Setup

1. Create and activate a virtual environment.
2. Install dependencies.

```bash
pip install -r requirements.txt
```

## Usage

### Detect objects in an image

```bash
python app.py --source sample.jpg --output outputs/annotated_sample.jpg
```

### Detect objects in a video

```bash
python app.py --source sample.mp4 --output outputs/annotated_video.mp4
```

### Detect objects from a webcam

```bash
python app.py --source 0
```

Press `q` to stop the webcam preview window.

### Run without opening a preview window

```bash
python app.py --source sample.mp4 --no-display --output outputs/annotated_video.mp4
```

### Download model files only

```bash
python app.py --download-only
```

### Limit the number of processed frames

```bash
python app.py --source sample.mp4 --max-frames 100 --no-display
```

## Output

If you do not provide a custom report path, the app writes a timestamped JSON report into `outputs/`.

Example structure:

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

## Limitations

- The detector uses a pre-trained model, so it can only recognize the classes listed above.
- Video and webcam counts are accumulated across frames and are not unique tracked object counts.
- Custom class support would require training or fine-tuning a separate detector on your own dataset.
