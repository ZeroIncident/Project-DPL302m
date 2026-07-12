#!/usr/bin/env python3
"""Run a YOLO11 or RT-DETR detection checkpoint on an image, video, or webcam."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import torch
from ultralytics import RTDETR, YOLO
from ultralytics.nn.tasks import torch_safe_load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Path to the trained best.pt file.")
    parser.add_argument("source", help="Image, video, stream URL, or webcam number such as 0.")
    parser.add_argument("--show", action="store_true", help="Show the live result; press q to stop.")
    return parser.parse_args()


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def load_model(weights: Path) -> tuple[YOLO | RTDETR, str]:
    checkpoint, _ = torch_safe_load(str(weights))
    checkpoint_model = checkpoint.get("ema") or checkpoint.get("model")
    is_rtdetr = checkpoint_model is not None and any(
        module.__class__.__name__ == "RTDETRDecoder" for module in checkpoint_model.modules()
    )
    if is_rtdetr:
        return RTDETR(str(weights)), "RT-DETR"
    return YOLO(str(weights)), "YOLO"


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    model, model_type = load_model(weights)
    device = pick_device()
    source = int(args.source) if args.source.isdigit() else args.source
    run_name = weights.parents[1].name if weights.parent.name == "weights" else weights.stem
    output_dir = (Path.cwd() / "demo_outputs").resolve()

    print(f"Model: {model_type}")
    print(f"Weights: {weights}")
    print(f"Device: {device}")
    if args.show:
        print("Press q in the video window to stop.")

    results = model.predict(
        source=source,
        device=device,
        imgsz=640,
        conf=0.25,
        stream=True,
        save=True,
        show=args.show,
        project=str(output_dir),
        name=run_name,
        exist_ok=True,
    )
    for _ in results:
        pass

    print(f"Saved to: {output_dir / run_name}")


if __name__ == "__main__":
    main()
