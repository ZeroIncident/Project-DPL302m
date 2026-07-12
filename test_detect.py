#!/usr/bin/env python3
"""Evaluate a trained YOLO11 or RT-DETR checkpoint on the test split."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

Path(".cache/matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))

import torch
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import RTDETR, YOLO
from ultralytics.nn.tasks import torch_safe_load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to the test dataset data.yaml.")
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        default=[
            Path("train-output/yolo_v11_n/weights/best.pt"),
            Path("train-output/yolo_v11_s/weights/best.pt"),
            Path("train-output/rtdetr_l/weights/best.pt"),
        ],
        help="Checkpoint paths. By default, test all three models in train-output.",
    )
    parser.add_argument("--imgsz", type=int, default=1024, help="Evaluation image size.")
    parser.add_argument("--batch", type=int, default=4, help="Evaluation batch size.")
    return parser.parse_args()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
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


def fix_data_path(data: Path) -> Path:
    """Make data.yaml portable after moving it between Kaggle and this project."""
    fixed = Path(".cache/data_test_fixed.yaml").resolve()
    lines = data.read_text().splitlines()
    output = []
    has_path = False
    for line in lines:
        if line.strip().startswith("path:"):
            output.append(f"path: {data.parent}")
            has_path = True
        else:
            output.append(line)
    if not has_path:
        output.insert(0, f"path: {data.parent}")
    fixed.parent.mkdir(parents=True, exist_ok=True)
    fixed.write_text("\n".join(output) + "\n")
    return fixed


def save_comparison(rows: list[dict[str, str | float]], output_dir: Path) -> None:
    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    metric_keys = ["precision", "recall", "map50", "map50_95"]
    metric_labels = ["Precision", "Recall", "mAP50", "mAP50-95"]
    x = np.arange(len(metric_keys))
    width = 0.8 / len(rows)

    fig, ax = plt.subplots(figsize=(11, 6))
    for index, row in enumerate(rows):
        offset = (index - (len(rows) - 1) / 2) * width
        values = [float(row[key]) for key in metric_keys]
        bars = ax.bar(x + offset, values, width, label=str(row["model"]))
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set_title("Model comparison on the test set")
    ax.set_ylabel("Score")
    ax.set_xticks(x, metric_labels)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data = args.data.expanduser().resolve()
    if not data.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data}")

    fixed_data = fix_data_path(data)
    device = pick_device()
    output_dir = (Path.cwd() / "test_outputs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float]] = []

    print(f"Dataset: {data}")
    print(f"Device: {device}")

    for weights_arg in args.weights:
        weights = weights_arg.expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}")

        model, model_type = load_model(weights)
        run_name = weights.parents[1].name if weights.parent.name == "weights" else weights.stem
        print(f"\nTesting {run_name} ({model_type})")
        print(f"Weights: {weights}")

        metrics = model.val(
            data=str(fixed_data),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=2,
            plots=True,
            project=str(output_dir),
            name=run_name,
            exist_ok=True,
        )
        rows.append(
            {
                "model": run_name,
                "type": model_type,
                "precision": metrics.box.mp,
                "recall": metrics.box.mr,
                "map50": metrics.box.map50,
                "map50_95": metrics.box.map,
            }
        )

    save_comparison(rows, output_dir)

    print("\nComparison")
    print(f"{'Model':<16} {'Precision':>10} {'Recall':>10} {'mAP50':>10} {'mAP50-95':>10}")
    for row in rows:
        print(
            f"{row['model']:<16} {row['precision']:>10.4f} {row['recall']:>10.4f} "
            f"{row['map50']:>10.4f} {row['map50_95']:>10.4f}"
        )
    print(f"\nSaved comparison to: {output_dir / 'comparison.png'}")


if __name__ == "__main__":
    main()
