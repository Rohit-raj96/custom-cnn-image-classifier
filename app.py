from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Object detection on custom images, videos, or live webcam input using MobileNet-SSD."
    )
    parser.add_argument(
        "--source",
        required=False,
        help="Image path, video path, or webcam index such as 0.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum confidence score for a detection to be reported.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save the annotated image or video.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path. Defaults to outputs/report_<timestamp>.json.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable preview windows. Useful for headless environments.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download model files even if they already exist locally.",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download the model files and exit.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit for video or webcam processing. 0 means no limit.",
    )
    return parser.parse_args()


def default_report_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("outputs") / f"report_{timestamp}.json"


def validate_arguments(args: argparse.Namespace) -> None:
    if not 0 <= args.confidence <= 1:
        raise RuntimeError("--confidence must be between 0 and 1.")

    if args.max_frames < 0:
        raise RuntimeError("--max-frames must be 0 or greater.")


def ensure_output_parent(path: Path | None) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def write_json_report(report_path: Path, payload: dict) -> None:
    ensure_output_parent(report_path)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_summary(detections: list[Detection]) -> dict[str, int]:
    return dict(Counter(detection.label for detection in detections))


def print_summary(summary: dict[str, int], mode: str) -> None:
    if not summary:
        print(f"No objects detected for {mode}.")
        return

    print(f"Detected labels for {mode}:")
    for label, count in sorted(summary.items()):
        print(f"- {label}: {count}")


def import_runtime_dependencies():
    try:
        import cv2
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "OpenCV is not installed. Run `python -m pip install -r requirements.txt` and try again."
        ) from error

    try:
        from detector import Detection, MobileNetSSDDetector, draw_detections
    except ModuleNotFoundError as error:
        missing_dependency = error.name or "a required dependency"
        raise RuntimeError(
            f"{missing_dependency} is not installed. Run `python -m pip install -r requirements.txt` and try again."
        ) from error

    return cv2, Detection, MobileNetSSDDetector, draw_detections


def open_writer(output_path: Path, fps: float, frame_size: tuple[int, int]):
    cv2, _, _, _ = import_runtime_dependencies()
    ensure_output_parent(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create output video: {output_path}")
    return writer


def is_image_file(source: Path) -> bool:
    return source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_video_file(source: Path) -> bool:
    return source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def process_image(
    detector,
    image_path: Path,
    output_path: Path | None,
    report_path: Path,
) -> None:
    cv2, _, _, draw_detections = import_runtime_dependencies()
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Unable to read image: {image_path}")

    detections = detector.detect(frame)
    summary = build_summary(detections)
    annotated_frame = draw_detections(frame, detections)

    if output_path is not None:
        ensure_output_parent(output_path)
        cv2.imwrite(str(output_path), annotated_frame)

    payload = {
        "mode": "image",
        "source": str(image_path),
        "summary": summary,
        "detections": [detection.to_dict() for detection in detections],
        "output_path": str(output_path) if output_path else None,
        "created_at": datetime.now().isoformat(),
    }
    write_json_report(report_path, payload)
    print_summary(summary, "image")
    print(f"Report saved to: {report_path}")
    if output_path:
        print(f"Annotated image saved to: {output_path}")


def process_stream(
    detector,
    source: str,
    output_path: Path | None,
    report_path: Path,
    display: bool,
    max_frames: int,
) -> None:
    cv2, _, _, draw_detections = import_runtime_dependencies()
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source: {source}")

    writer = None
    total_detections: list[dict] = []
    label_counter: Counter[str] = Counter()
    frame_index = 0
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 20.0

    try:
        while True:
            grabbed, frame = capture.read()
            if not grabbed:
                break

            frame_index += 1
            detections = detector.detect(frame)
            annotated_frame = draw_detections(frame, detections)

            label_counter.update(detection.label for detection in detections)
            if detections:
                total_detections.append(
                    {
                        "frame_index": frame_index,
                        "detections": [detection.to_dict() for detection in detections],
                    }
                )

            if output_path is not None and writer is None:
                height, width = annotated_frame.shape[:2]
                writer = open_writer(output_path, fps, (width, height))

            if writer is not None:
                writer.write(annotated_frame)

            if display:
                cv2.imshow("Object Detection", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if max_frames and frame_index >= max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    payload = {
        "mode": "stream",
        "source": source,
        "frames_processed": frame_index,
        "frames_with_detections": len(total_detections),
        "summary": dict(label_counter),
        "note": "For video and webcam sources, counts represent detections accumulated across frames.",
        "frame_detections": total_detections,
        "output_path": str(output_path) if output_path else None,
        "created_at": datetime.now().isoformat(),
    }
    write_json_report(report_path, payload)
    print_summary(dict(label_counter), "stream")
    print(f"Frames processed: {frame_index}")
    print(f"Report saved to: {report_path}")
    if output_path:
        print(f"Annotated video saved to: {output_path}")


def run() -> int:
    args = parse_arguments()
    validate_arguments(args)
    report_path = args.report or default_report_path()

    _, _, MobileNetSSDDetector, _ = import_runtime_dependencies()
    detector = MobileNetSSDDetector(
        confidence_threshold=args.confidence,
        force_download=args.force_download,
    )

    if args.download_only:
        print("Model files are ready in the models directory.")
        return 0

    if not args.source:
        raise RuntimeError("Please provide --source. Use an image path, video path, or webcam index such as 0.")

    source_path = Path(args.source)
    if source_path.exists() and is_image_file(source_path):
        process_image(detector, source_path, args.output, report_path)
        return 0

    if source_path.exists() and is_video_file(source_path):
        process_stream(
            detector,
            str(source_path),
            args.output,
            report_path,
            display=not args.no_display,
            max_frames=args.max_frames,
        )
        return 0

    if args.source.isdigit():
        process_stream(
            detector,
            args.source,
            args.output,
            report_path,
            display=not args.no_display,
            max_frames=args.max_frames,
        )
        return 0

    raise RuntimeError(
        "Unsupported source. Provide an existing image, an existing video, or a webcam index such as 0."
    )


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        return 130
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
