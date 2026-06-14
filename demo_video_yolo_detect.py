#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ultralytics>=8.3.0",
#   "torch>=2.3.0",
#   "torchvision>=0.18.0",
#   "opencv-python>=4.10.0",
# ]
# ///
"""Run the trained YOLO detection model on a video file or webcam."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import cv2
import torch
from ultralytics import YOLO


DEFAULT_WEIGHT_CANDIDATES = [
    Path("runs/detect/taco_detect_mac_trial/weights/best.pt"),
    Path("runs/detect/taco_detect_mac_trial/weights/last.pt"),
    Path("runs/detect/runs/detect/taco_detect_mac_trial/weights/best.pt"),
    Path("runs/detect/runs/detect/taco_detect_mac_trial/weights/last.pt"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo YOLO detection on a video or webcam.")
    parser.add_argument(
        "--source",
        required=True,
        help="Video path, image path, stream URL, or webcam index like 0.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to best.pt or last.pt. If omitted, common run folders are searched.",
    )
    parser.add_argument("--output", type=Path, default=Path("demo_outputs/detect_demo.mp4"))
    parser.add_argument("--device", default="auto", help="auto, mps, cpu, or CUDA device id.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means process the whole video.")
    return parser.parse_args()


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def resolve_weights(requested: Path | None) -> Path:
    if requested is not None:
        weights = requested.expanduser().resolve()
        if not weights.exists():
            raise FileNotFoundError(f"Weights not found: {weights}")
        return weights

    for candidate in DEFAULT_WEIGHT_CANDIDATES:
        if candidate.exists():
            return candidate.resolve()
    candidates = "\n".join(f"  - {path}" for path in DEFAULT_WEIGHT_CANDIDATES)
    raise FileNotFoundError(f"No default weights found. Pass --weights explicitly.\n{candidates}")


def parse_source(source: str) -> str | int:
    return int(source) if source.isdigit() else source


def main() -> None:
    args = parse_args()
    weights = resolve_weights(args.weights)
    device = pick_device(args.device)
    source = parse_source(args.source)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Weights: {weights}")
    print(f"Source: {source}")
    print(f"Output: {args.output.resolve()}")
    print(f"Device: {device}")

    model = YOLO(str(weights))
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        raise RuntimeError("Could not read video dimensions.")

    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output writer: {args.output}")

    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = model.predict(
                frame,
                task="detect",
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                verbose=False,
            )[0]
            annotated = result.plot()
            if annotated.shape[1] != width or annotated.shape[0] != height:
                annotated = cv2.resize(annotated, (width, height))

            writer.write(annotated)
            frame_count += 1

            if args.show:
                cv2.imshow("YOLO detection demo", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Processed frames: {frame_count}")


if __name__ == "__main__":
    main()
