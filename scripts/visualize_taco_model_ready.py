#!/usr/bin/env python3
"""Generate report-ready visualizations for a converted TACO YOLO dataset."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

REPO_CACHE = Path(".cache").resolve()
REPO_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(REPO_CACHE))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SPLITS = ("train", "val", "test")
SPLIT_COLORS = {"train": "#2B6CB0", "val": "#38A169", "test": "#DD6B20"}
ACCENT = "#2D3748"
MUTED = "#718096"
GRID = "#E2E8F0"
GENERATED_STEMS = (
    "01_dataset_readiness_overview",
    "02_raw_taco_distribution",
    "04_converted_class_balance",
    "05_annotation_density_and_box_scale",
    "07_scene_background_context",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize raw TACO annotations and a converted YOLO dataset."
    )
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset_yolo_detect_6_801010"))
    parser.add_argument("--output", type=Path, default=Path("report_visuals/taco_model_ready_6"))
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def labelize(name: str) -> str:
    return name.replace("_", " ").title()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.8,
            "xtick.color": ACCENT,
            "ytick.color": ACCENT,
            "text.color": ACCENT,
            "axes.labelcolor": ACCENT,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output: Path, stem: str) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{stem}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def add_source_note(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=8, color=MUTED)


def clean_previous_outputs(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for stem in GENERATED_STEMS:
        path = output / f"{stem}.png"
        if path.exists():
            path.unlink()


def compute_raw_stats(annotations_data: dict, class_mapping: dict) -> dict:
    images = annotations_data["images"]
    annotations = annotations_data["annotations"]
    categories = {category["id"]: category for category in annotations_data["categories"]}
    image_by_id = {image["id"]: image for image in images}
    raw_category_counts = Counter(annotation["category_id"] for annotation in annotations)
    supercategory_counts = Counter(categories[annotation["category_id"]]["supercategory"] for annotation in annotations)

    annotations_per_image = Counter(annotation["image_id"] for annotation in annotations)
    density = [annotations_per_image[image["id"]] for image in images]

    relative_areas = []
    for annotation in annotations:
        image = image_by_id[annotation["image_id"]]
        _, _, width, height = annotation["bbox"]
        image_area = max(float(image["width"]) * float(image["height"]), 1.0)
        relative_areas.append((float(width) * float(height)) / image_area * 100.0)

    scene_counts = Counter()
    scene_names = {item["id"]: item["name"] for item in annotations_data.get("scene_categories", [])}
    for scene_annotation in annotations_data.get("scene_annotations", []):
        for scene_id in scene_annotation.get("background_ids", []):
            scene_counts[scene_id] += 1

    category_to_output = {}
    for group in class_mapping["groups"]:
        for category in group["categories"]:
            category_to_output[category["id"]] = group["name"]

    raw_to_output_counts = Counter()
    for category_id, count in raw_category_counts.items():
        raw_to_output_counts[category_to_output.get(category_id, "dropped")] += count

    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "raw_category_counts": raw_category_counts,
        "supercategory_counts": supercategory_counts,
        "annotations_per_image": density,
        "relative_bbox_area_pct": relative_areas,
        "scene_counts": scene_counts,
        "scene_names": scene_names,
        "raw_to_output_counts": raw_to_output_counts,
    }


def render_readiness_overview(
    conversion: dict,
    validation: dict,
    class_mapping: dict,
    output: Path,
) -> Path:
    source = conversion["source"]
    summary = conversion["summary"]
    split_text = "/".join(str(validation["summary"][split]["images"]) for split in SPLITS)
    kpis = [
        ("Source images", f"{source['images']:,}", "Raw TACO images"),
        ("Raw boxes", f"{source['annotations']:,}", "COCO annotations"),
        ("YOLO boxes", f"{summary['written_bboxes']:,}", "Boxes kept after filtering"),
        ("YOLO classes", f"{len(class_mapping['classes'])}", "Output train classes"),
        ("Split images", split_text, "Train / val / test"),
        ("Train boxes", f"{validation['summary']['train']['boxes']:,}", "Training annotations"),
        ("Val boxes", f"{validation['summary']['val']['boxes']:,}", "Validation annotations"),
        ("Test boxes", f"{validation['summary']['test']['boxes']:,}", "Test annotations"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.5))
    fig.suptitle("TACO YOLO Dataset Readiness Overview", fontsize=18, fontweight="bold", y=0.98)
    for ax, (title, value, subtitle) in zip(axes.flat, kpis):
        ax.set_axis_off()
        ax.add_patch(plt.Rectangle((0.02, 0.05), 0.96, 0.86, fill=False, linewidth=1.5, edgecolor="#CBD5E0"))
        ax.text(0.08, 0.73, title, fontsize=10, color=MUTED, transform=ax.transAxes)
        ax.text(0.08, 0.43, value, fontsize=26, fontweight="bold", color=ACCENT, transform=ax.transAxes)
        ax.text(0.08, 0.20, subtitle, fontsize=9, color=MUTED, transform=ax.transAxes)

    add_source_note(fig, "Source: data/annotations.json, conversion_report.json, validation_report.json")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    return save_figure(fig, output, "01_dataset_readiness_overview")


def render_raw_distribution(raw_stats: dict, output: Path) -> Path:
    categories = raw_stats["categories"]
    raw_items = raw_stats["raw_category_counts"].most_common()

    fig, axes = plt.subplots(1, 2, figsize=(18, 18), gridspec_kw={"width_ratios": [1.45, 1]})
    raw_class_count = len(categories)
    output_class_count = len(raw_stats["raw_to_output_counts"]) - int(raw_stats["raw_to_output_counts"].get("dropped", 0) > 0)
    fig.suptitle(f"TACO {raw_class_count}-Class Label Distribution", fontsize=18, fontweight="bold")

    names = [categories[category_id]["name"] for category_id, _ in raw_items][::-1]
    counts = [count for _, count in raw_items][::-1]
    y = np.arange(len(names))
    axes[0].barh(y, counts, color="#2B6CB0", height=0.72)
    axes[0].set_yticks(y, [textwrap.shorten(name, width=36, placeholder="...") for name in names], fontsize=7)
    axes[0].set_title(f"All {raw_class_count} Original TACO Classes")
    axes[0].set_xlabel("Bounding boxes")
    axes[0].grid(axis="x", color=GRID, linewidth=0.8)
    for i, count in enumerate(counts):
        axes[0].text(count + max(counts) * 0.008, i, f"{count:,}", va="center", fontsize=6.5)

    super_items = raw_stats["supercategory_counts"].most_common()[::-1]
    super_names = [name for name, _ in super_items]
    super_counts = [count for _, count in super_items]
    y2 = np.arange(len(super_names))
    axes[1].barh(y2, super_counts, color="#DD6B20", height=0.66)
    axes[1].set_yticks(y2, [textwrap.shorten(name, width=34, placeholder="...") for name in super_names])
    axes[1].set_title("TACO Supercategory Volume")
    axes[1].set_xlabel("Bounding boxes")
    axes[1].grid(axis="x", color=GRID, linewidth=0.8)
    for i, count in enumerate(super_counts):
        axes[1].text(count + max(super_counts) * 0.01, i, f"{count:,}", va="center", fontsize=8)

    add_source_note(
        fig,
        f"Raw category distribution is shown for context; the converted YOLO dataset uses {output_class_count} output classes plus optional dropped categories.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return save_figure(fig, output, "02_raw_taco_distribution")


def render_class_balance(validation: dict, output: Path) -> Path:
    rows = validation["class_distribution"]
    classes = [row["class"] for row in rows]
    totals = np.array([sum(row[split] for split in SPLITS) for row in rows])
    split_values = {split: np.array([row[split] for row in rows]) for split in SPLITS}
    split_percentages = {
        split: np.divide(split_values[split], totals, out=np.zeros_like(totals, dtype=float), where=totals > 0) * 100.0
        for split in SPLITS
    }

    height = max(6.5, len(classes) * 0.75)
    fig, axes = plt.subplots(1, 2, figsize=(18, height), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.suptitle(f"Converted {len(classes)}-Class Dataset Balance", fontsize=18, fontweight="bold")

    y = np.arange(len(classes))
    left = np.zeros(len(classes))
    for split in SPLITS:
        axes[0].barh(y, split_values[split], left=left, color=SPLIT_COLORS[split], label=split.title())
        left += split_values[split]
    axes[0].set_yticks(y, [textwrap.shorten(labelize(name), width=30, placeholder="...") for name in classes], fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Bounding boxes")
    axes[0].set_title("Class volume by split")
    axes[0].grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].legend(ncol=3, frameon=False, loc="lower right")

    left_pct = np.zeros(len(classes))
    for split in SPLITS:
        axes[1].barh(y, split_percentages[split], left=left_pct, color=SPLIT_COLORS[split], label=split.title())
        left_pct += split_percentages[split]
    axes[1].axvline(80, color="#4A5568", linestyle="--", linewidth=0.9, alpha=0.65)
    axes[1].axvline(90, color="#4A5568", linestyle="--", linewidth=0.9, alpha=0.65)
    axes[1].set_yticks(y, [textwrap.shorten(labelize(name), width=28, placeholder="...") for name in classes], fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Percent of class boxes")
    axes[1].set_title(
        f"Per-class split mix (max non-empty class error {validation['max_class_ratio_error_pct']:.3f}%)"
    )
    axes[1].grid(axis="x", color=GRID, linewidth=0.8)

    add_source_note(fig, "Image split remains 80/10/10; class balance is optimized during conversion and reported, not forced exactly.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return save_figure(fig, output, "04_converted_class_balance")


def render_density_and_box_scale(raw_stats: dict, output: Path) -> Path:
    density = np.array(raw_stats["annotations_per_image"])
    area_pct = np.array(raw_stats["relative_bbox_area_pct"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle("Annotation Density and Bounding Box Scale", fontsize=18, fontweight="bold")

    bins = np.arange(1, max(density) + 2) - 0.5
    axes[0].hist(density, bins=bins, color="#2B6CB0", edgecolor="white")
    axes[0].set_title(f"Objects per image (mean {density.mean():.2f}, median {np.median(density):.0f})")
    axes[0].set_xlabel("Annotated objects in one image")
    axes[0].set_ylabel("Images")
    axes[0].set_xlim(0.5, min(max(density) + 0.5, 30.5))
    axes[0].grid(axis="y", color=GRID, linewidth=0.8)
    if max(density) > 30:
        axes[0].text(0.98, 0.92, f"Max: {int(max(density))}", ha="right", transform=axes[0].transAxes)

    clipped_area = np.clip(area_pct, 0, np.percentile(area_pct, 99))
    axes[1].hist(clipped_area, bins=35, color="#38A169", edgecolor="white")
    axes[1].axvline(np.median(area_pct), color=ACCENT, linestyle="--", linewidth=1.2, label=f"Median {np.median(area_pct):.3f}%")
    axes[1].set_title("Bounding box area as percent of image area")
    axes[1].set_xlabel("Box area (% of image)")
    axes[1].set_ylabel("Boxes")
    axes[1].grid(axis="y", color=GRID, linewidth=0.8)
    axes[1].legend(frameon=False)

    add_source_note(
        fig,
        "Area chart clips the x-axis at the 99th percentile for readability; all summary values use the full data.",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    return save_figure(fig, output, "05_annotation_density_and_box_scale")


def render_scene_context(raw_stats: dict, output: Path) -> Path | None:
    scene_counts = raw_stats["scene_counts"]
    if not scene_counts:
        return None

    scene_names = raw_stats["scene_names"]
    items = sorted(scene_counts.items(), key=lambda item: item[1])
    names = [scene_names.get(scene_id, f"Unknown scene {scene_id}") for scene_id, _ in items]
    counts = [count for _, count in items]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Scene and Background Context", fontsize=18, fontweight="bold")
    y = np.arange(len(names))
    ax.barh(y, counts, color="#319795")
    ax.set_yticks(y, names)
    ax.set_xlabel("Scene annotations")
    ax.set_title("Background labels indicate visual diversity across the raw TACO data")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for i, count in enumerate(counts):
        ax.text(count + max(counts) * 0.01, i, f"{count:,}", va="center", fontsize=9)

    add_source_note(fig, "Some images contain multiple background labels, so counts can exceed the number of images.")
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    return save_figure(fig, output, "07_scene_background_context")


def write_summary_tables(
    output: Path,
    conversion: dict,
    validation: dict,
    class_mapping: dict,
    raw_stats: dict,
) -> Path:
    path = output / "summary_tables.csv"
    output.mkdir(parents=True, exist_ok=True)
    rows = []

    source = conversion["source"]
    summary = conversion["summary"]
    rows.extend(
        [
            ("overview", "source_images", source["images"]),
            ("overview", "raw_annotations", source["annotations"]),
            ("overview", "raw_categories", source["categories"]),
            ("overview", "output_classes", len(class_mapping["classes"])),
            ("overview", "written_yolo_boxes", summary["written_bboxes"]),
            ("overview", "dropped_bboxes", summary.get("dropped_bboxes", 0)),
            ("overview", "clamped_bboxes", summary.get("clamped_bboxes", 0)),
            ("overview", "duplicate_hashes_between_splits", validation["duplicate_hashes_between_splits"]),
            ("overview", "max_class_ratio_error_pct", validation["max_class_ratio_error_pct"]),
        ]
    )
    for split in SPLITS:
        split_summary = validation["summary"][split]
        rows.extend(
            [
                (f"split_{split}", "images", split_summary["images"]),
                (f"split_{split}", "labels", split_summary["labels"]),
                (f"split_{split}", "boxes", split_summary["boxes"]),
                (f"split_{split}", "classes_present", split_summary["classes_present"]),
            ]
        )
    for name, ok in validation["checks"].items():
        rows.append(("validation_check", name, str(ok)))
    for item in validation["class_distribution"]:
        total = sum(item[split] for split in SPLITS)
        rows.append(("final_class_total", item["class"], total))
        for split in SPLITS:
            rows.append((f"final_class_{split}", item["class"], item[split]))
            rows.append((f"final_class_{split}_pct", item["class"], item[f"{split}_pct"]))
    for category_id, count in raw_stats["raw_category_counts"].most_common():
        category = raw_stats["categories"][category_id]
        rows.append(("raw_category_count", f"{category_id}:{category['name']}", count))
    for supercategory, count in raw_stats["supercategory_counts"].most_common():
        rows.append(("raw_supercategory_count", supercategory, count))
    for group in class_mapping["groups"]:
        rows.append(("mapping_category_count", group["name"], len(group["categories"])))
        rows.append(("mapping_box_count", group["name"], raw_stats["raw_to_output_counts"][group["name"]]))
    for category in class_mapping.get("dropped_categories", []):
        rows.append(("dropped_category", f"{category['id']}:{category['name']}", category["annotation_count"]))
    scene_names = raw_stats["scene_names"]
    for scene_id, count in raw_stats["scene_counts"].most_common():
        rows.append(("scene_background_count", scene_names.get(scene_id, f"Unknown scene {scene_id}"), count))

    density = np.array(raw_stats["annotations_per_image"])
    area_pct = np.array(raw_stats["relative_bbox_area_pct"])
    rows.extend(
        [
            ("annotation_density", "mean_objects_per_image", f"{density.mean():.4f}"),
            ("annotation_density", "median_objects_per_image", f"{np.median(density):.4f}"),
            ("annotation_density", "max_objects_per_image", int(density.max())),
            ("bbox_area_pct", "median", f"{np.median(area_pct):.4f}"),
            ("bbox_area_pct", "p90", f"{np.percentile(area_pct, 90):.4f}"),
            ("bbox_area_pct", "max", f"{area_pct.max():.4f}"),
        ]
    )

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["section", "metric", "value"])
        writer.writerows(rows)
    return path


def write_markdown_report(
    output: Path,
    figure_paths: list[Path],
    conversion: dict,
    validation: dict,
    class_mapping: dict,
    raw_stats: dict,
) -> Path:
    source = conversion["source"]
    summary = conversion["summary"]
    split_summary = validation["summary"]
    density = np.array(raw_stats["annotations_per_image"])
    area_pct = np.array(raw_stats["relative_bbox_area_pct"])

    captions = {
        "01_dataset_readiness_overview": "A compact factual overview of source size, converted labels, output classes, and split volume.",
        "02_raw_taco_distribution": "The complete raw TACO distribution with source supercategory volume for context.",
        "04_converted_class_balance": "Per-class train, validation, and test box counts for the converted YOLO dataset.",
        "05_annotation_density_and_box_scale": "Object density and box scale summarize detection difficulty in the source annotations.",
        "07_scene_background_context": "Scene labels show varied visual contexts in the underlying image collection.",
    }
    lines = [
        "# TACO Model-Ready Dataset Visual Report",
        "",
        "## Key Takeaways",
        "",
        f"- The source TACO data contains **{source['images']:,} images**, **{source['annotations']:,} bounding boxes**, and **{source['categories']} raw categories**.",
        f"- The conversion writes **{summary['written_bboxes']:,}/{source['annotations']:,} boxes** into YOLO format, drops **{summary.get('dropped_bboxes', 0):,}** low-support boxes, and outputs **{len(class_mapping['classes'])} classes**.",
        f"- The split contains **{split_summary['train']['images']:,} train**, **{split_summary['val']['images']:,} validation**, and **{split_summary['test']['images']:,} test** images.",
        f"- **{validation['classes_with_boxes']}** output classes have at least one annotation in the converted labels.",
        f"- Annotation density averages **{density.mean():.2f} objects/image** with a median bounding box area of **{np.median(area_pct):.3f}%** of image area.",
        "",
        "## Figures",
        "",
    ]
    for path in figure_paths:
        stem = path.stem
        lines.extend(
            [
                f"### {stem.replace('_', ' ').title()}",
                "",
                captions.get(stem, ""),
                "",
                f"![{stem}]({path.name})",
                "",
            ]
        )
    lines.extend(
        [
            "## Reproducibility",
            "",
            "Run from the repository root:",
            "",
            "```bash",
            ".venv/bin/python scripts/visualize_taco_model_ready.py",
            "```",
            "",
        ]
    )

    path = output / "summary_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def validate_expected_totals(conversion: dict, validation: dict, class_mapping: dict) -> None:
    summary = conversion["summary"]
    split_summary = validation["summary"]
    image_targets = validation.get("image_targets", {})
    total_validated_boxes = sum(split_summary[split]["boxes"] for split in SPLITS)
    expected = {
        "written boxes": summary["written_bboxes"] == total_validated_boxes,
        "output classes": len(class_mapping["classes"]) == validation["output_classes"],
        "train images": split_summary["train"]["images"] == image_targets.get("train"),
        "val images": split_summary["val"]["images"] == image_targets.get("val"),
        "test images": split_summary["test"]["images"] == image_targets.get("test"),
        "validation checks": all(validation["checks"].values()),
        "duplicate hashes": validation["duplicate_hashes_between_splits"] == 0,
    }
    failed = [name for name, ok in expected.items() if not ok]
    if failed:
        raise RuntimeError("Unexpected dataset totals: " + ", ".join(failed))


def main() -> None:
    args = parse_args()
    setup_style()

    conversion_path = args.dataset / "conversion_report.json"
    validation_path = args.dataset / "validation_report.json"
    mapping_path = args.dataset / "class_mapping.json"
    annotations_data = load_json(args.annotations)
    conversion = load_json(conversion_path)
    validation = load_json(validation_path)
    class_mapping = load_json(mapping_path)
    raw_stats = compute_raw_stats(annotations_data, class_mapping)
    validate_expected_totals(conversion, validation, class_mapping)

    clean_previous_outputs(args.output)
    figure_paths = [
        render_readiness_overview(conversion, validation, class_mapping, args.output),
        render_raw_distribution(raw_stats, args.output),
        render_class_balance(validation, args.output),
        render_density_and_box_scale(raw_stats, args.output),
    ]
    scene_path = render_scene_context(raw_stats, args.output)
    if scene_path:
        figure_paths.append(scene_path)

    table_path = write_summary_tables(args.output, conversion, validation, class_mapping, raw_stats)
    report_path = write_markdown_report(args.output, figure_paths, conversion, validation, class_mapping, raw_stats)

    print(f"Wrote {len(figure_paths)} figure files to {args.output}")
    for path in figure_paths:
        print(f" - {path}")
    print(f"Wrote {table_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
