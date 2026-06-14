#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ultralytics>=8.3.0",
#   "torch>=2.3.0",
#   "torchvision>=0.18.0",
# ]
# ///
"""Train YOLO detection on the 60-class TACO dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO detection on this Mac.")
    parser.add_argument("--data", type=Path, default=Path("dataset_yolo_detect_60_801010/data.yaml"))
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Stop early after this many epochs without validation improvement.",
    )
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="taco_60class_801010")
    parser.add_argument("--device", default="auto", help="auto, mps, cpu, or CUDA device id.")
    return parser.parse_args()


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    device = pick_device(args.device)
    print(f"Using device: {device}")
    print(f"Dataset: {data_path}")
    print(f"Model: {args.model}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        task="detect",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        cache=False,
        plots=True,
        val=True,
        amp=False,
    )


if __name__ == "__main__":
    main()
