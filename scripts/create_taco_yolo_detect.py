#!/usr/bin/env python3
"""Convert TACO COCO annotations to a grouped YOLO detect dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
DEFAULT_MIN_CATEGORY_COUNT = 50

TACO_SIX_GROUPS = [
    {
        "name": "plastic_rigid",
        "description": "Rigid plastic items such as bottles, caps, lids, cups, containers, utensils, and straws.",
        "category_names": (
            "Other plastic bottle",
            "Clear plastic bottle",
            "Plastic bottle cap",
            "Disposable plastic cup",
            "Other plastic cup",
            "Plastic lid",
            "Other plastic",
            "Spread tub",
            "Tupperware",
            "Disposable food container",
            "Other plastic container",
            "Plastic utensils",
            "Plastic straw",
            "Squeezable tube",
        ),
    },
    {
        "name": "plastic_film_wrapper",
        "description": "Flexible plastic film, wrappers, bags, packets, and rings.",
        "category_names": (
            "Plastic film",
            "Six pack rings",
            "Garbage bag",
            "Other plastic wrapper",
            "Single-use carrier bag",
            "Polypropylene bag",
            "Crisp packet",
        ),
    },
    {
        "name": "paper_cardboard",
        "description": "Paper, cardboard, paper bags, cartons, and paper cups.",
        "category_names": (
            "Toilet tube",
            "Other carton",
            "Egg carton",
            "Drink carton",
            "Corrugated carton",
            "Meal carton",
            "Pizza box",
            "Paper cup",
            "Magazine paper",
            "Tissues",
            "Wrapping paper",
            "Normal paper",
            "Paper bag",
            "Plastified paper bag",
            "Paper straw",
        ),
    },
    {
        "name": "metal",
        "description": "Metal and aluminium items, including cans, caps, lids, foil, tabs, and scrap metal.",
        "category_names": (
            "Aluminium foil",
            "Battery",
            "Aluminium blister pack",
            "Carded blister pack",
            "Food Can",
            "Aerosol",
            "Drink can",
            "Metal bottle cap",
            "Metal lid",
            "Pop tab",
            "Scrap metal",
        ),
    },
    {
        "name": "glass",
        "description": "Glass bottles, jars, cups, and broken glass.",
        "category_names": (
            "Glass bottle",
            "Broken glass",
            "Glass cup",
            "Glass jar",
        ),
    },
    {
        "name": "other_litter",
        "description": "Common leftover litter that does not fit the cleaner material groups.",
        "category_names": (
            "Food waste",
            "Foam cup",
            "Foam food container",
            "Plastic glooves",
            "Rope & strings",
            "Shoe",
            "Styrofoam piece",
            "Unlabeled litter",
            "Cigarette",
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--output", type=Path, default=Path("dataset_yolo_detect_6_801010"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--class-mode",
        choices=("six_groups", "identity"),
        default="six_groups",
        help="six_groups merges TACO categories into 6 trainable classes; identity keeps source categories.",
    )
    parser.add_argument(
        "--min-category-count",
        type=int,
        default=DEFAULT_MIN_CATEGORY_COUNT,
        help="Drop source categories with fewer annotations before writing YOLO labels. Use 0 to keep all.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def ordered_categories(categories: list[dict]) -> list[dict]:
    ordered = sorted(categories, key=lambda category: category["id"])
    duplicate_ids = [
        category_id
        for category_id, count in Counter(category["id"] for category in ordered).items()
        if count > 1
    ]
    if duplicate_ids:
        raise ValueError(f"Duplicate category ids: {duplicate_ids}")
    return ordered


def class_names(categories: list[dict]) -> list[str]:
    return [category["name"] for category in ordered_categories(categories)]


def category_to_class(categories: list[dict]) -> dict[int, int]:
    return {category["id"]: class_id for class_id, category in enumerate(ordered_categories(categories))}


def category_annotation_counts(annotations: list[dict]) -> Counter:
    return Counter(annotation["category_id"] for annotation in annotations)


def category_with_count(category: dict, counts: Counter) -> dict:
    return {
        "id": category["id"],
        "name": category["name"],
        "supercategory": category.get("supercategory"),
        "annotation_count": counts[category["id"]],
    }


def build_class_mapping(
    categories: list[dict],
    annotations: list[dict],
    class_mode: str,
    min_category_count: int,
) -> tuple[list[str], dict[int, int], dict]:
    ordered = ordered_categories(categories)
    counts = category_annotation_counts(annotations)
    kept_ids: set[int] = set()
    cat_to_cls: dict[int, int] = {}
    groups = []

    if class_mode == "identity":
        for category in ordered:
            count = counts[category["id"]]
            if count < min_category_count:
                continue
            class_id = len(groups)
            cat_to_cls[category["id"]] = class_id
            kept_ids.add(category["id"])
            groups.append(
                {
                    "id": class_id,
                    "name": category["name"],
                    "description": "Original TACO category.",
                    "source_category_count": 1,
                    "source_box_count": count,
                    "categories": [category_with_count(category, counts)],
                }
            )
    else:
        category_by_name = {category["name"]: category for category in ordered}
        unknown_names = sorted(
            {
                name
                for group in TACO_SIX_GROUPS
                for name in group["category_names"]
                if name not in category_by_name
            }
        )
        if unknown_names:
            raise ValueError(f"Grouping references unknown TACO categories: {unknown_names}")

        for group in TACO_SIX_GROUPS:
            kept_categories = []
            for category_name in group["category_names"]:
                category = category_by_name[category_name]
                count = counts[category["id"]]
                if count < min_category_count:
                    continue
                kept_categories.append(category_with_count(category, counts))

            if not kept_categories:
                continue

            class_id = len(groups)
            for category in kept_categories:
                cat_to_cls[category["id"]] = class_id
                kept_ids.add(category["id"])
            groups.append(
                {
                    "id": class_id,
                    "name": group["name"],
                    "description": group["description"],
                    "source_category_count": len(kept_categories),
                    "source_box_count": sum(category["annotation_count"] for category in kept_categories),
                    "categories": kept_categories,
                }
            )

        unmapped_kept = [
            category["name"]
            for category in ordered
            if counts[category["id"]] >= min_category_count and category["id"] not in kept_ids
        ]
        if unmapped_kept:
            raise ValueError(f"Categories above min count are not assigned to a group: {unmapped_kept}")

    if not groups:
        raise ValueError("No output classes remain after filtering.")

    dropped_categories = []
    for category in ordered:
        if category["id"] in kept_ids:
            continue
        count = counts[category["id"]]
        reason = (
            f"annotation_count_lt_{min_category_count}"
            if count < min_category_count
            else f"not_mapped_by_{class_mode}"
        )
        dropped_categories.append({**category_with_count(category, counts), "reason": reason})

    classes = [group["name"] for group in groups]
    mapping = {
        "mode": class_mode,
        "min_category_count": min_category_count,
        "classes": [
            {
                "id": group["id"],
                "name": group["name"],
                "description": group["description"],
                "source_category_count": group["source_category_count"],
                "source_box_count": group["source_box_count"],
            }
            for group in groups
        ],
        "groups": groups,
        "dropped_categories": dropped_categories,
    }
    return classes, cat_to_cls, mapping


def safe_stem(file_name: str) -> str:
    path = Path(file_name)
    prefix = "__".join(path.parts[:-1])
    return f"{prefix}__{path.stem}" if prefix else path.stem


def image_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists. Use --overwrite.")
        shutil.rmtree(output)
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)


def yolo_bbox(bbox: list[float], width: int, height: int, report: Counter) -> list[float] | None:
    x, y, w, h = map(float, bbox)
    x1, y1 = max(x, 0.0), max(y, 0.0)
    x2, y2 = min(x + w, width), min(y + h, height)
    if (x1, y1, x2, y2) != (x, y, x + w, y + h):
        report["clamped_bboxes"] += 1
    if x2 <= x1 or y2 <= y1:
        report["skipped_bboxes"] += 1
        return None
    return [
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    ]


def score(split_counts: dict[str, Counter], total_counts: Counter, class_count: int) -> float:
    loss = 0.0
    for split, ratio in SPLITS.items():
        for class_id in range(class_count):
            target = total_counts[class_id] * ratio
            loss += (split_counts[split][class_id] - target) ** 2 / (target + 1.0)
    return loss


def make_units(
    images: list[dict],
    annotations_by_image: dict[int, list[dict]],
    cat_to_cls: dict[int, int],
    data_root: Path,
) -> tuple[list[dict], Counter]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for image in images:
        path = data_root / image["file_name"]
        groups[image_hash(path) if path.exists() else f"missing:{image['id']}"].append(image)

    units, total_counts = [], Counter()
    for grouped_images in groups.values():
        counts = Counter()
        for image in grouped_images:
            for ann in annotations_by_image[image["id"]]:
                class_id = cat_to_cls.get(ann["category_id"])
                if class_id is not None:
                    counts[class_id] += 1
        units.append({"images": grouped_images, "counts": counts, "split": None})
        total_counts.update(counts)
    return units, total_counts


def split_units(
    units: list[dict],
    total_counts: Counter,
    image_count: int,
    seed: int,
    class_count: int,
) -> dict[int, str]:
    rng = random.Random(seed)
    targets = {
        "val": round(image_count * SPLITS["val"]),
        "test": round(image_count * SPLITS["test"]),
    }
    targets["train"] = image_count - targets["val"] - targets["test"]

    def priority(unit: dict) -> tuple[int, float, int, float]:
        rarity = sum(v / max(total_counts[k], 1) for k, v in unit["counts"].items())
        return len(unit["images"]), rarity, sum(unit["counts"].values()), rng.random()

    rng.shuffle(units)
    units.sort(key=priority, reverse=True)
    split_counts = {split: Counter() for split in SPLITS}
    split_sizes = Counter()

    for unit in units:
        size = len(unit["images"])
        candidates = [s for s in SPLITS if split_sizes[s] + size <= targets[s]]
        if not candidates:
            raise RuntimeError("Cannot create exact duplicate-aware split.")
        best = min(
            candidates,
            key=lambda s: score(
                {**split_counts, s: split_counts[s] + unit["counts"]},
                total_counts,
                class_count,
            ),
        )
        unit["split"] = best
        split_counts[best].update(unit["counts"])
        split_sizes[best] += size

    # Small local search: swap same-size units if class balance improves.
    current = score(split_counts, total_counts, class_count)
    for _ in range(200_000):
        a, b = rng.sample(units, 2)
        if a["split"] == b["split"] or len(a["images"]) != len(b["images"]):
            continue
        sa, sb = a["split"], b["split"]
        split_counts[sa] -= a["counts"]
        split_counts[sa].update(b["counts"])
        split_counts[sb] -= b["counts"]
        split_counts[sb].update(a["counts"])
        improved = score(split_counts, total_counts, class_count)
        if improved < current:
            a["split"], b["split"], current = sb, sa, improved
        else:
            split_counts[sa] -= b["counts"]
            split_counts[sa].update(a["counts"])
            split_counts[sb] -= a["counts"]
            split_counts[sb].update(b["counts"])

    return {image["id"]: unit["split"] for unit in units for image in unit["images"]}


def write_metadata(output: Path, classes: list[str], class_mapping: dict, report: dict) -> None:
    names = "\n".join(f"  {i}: \"{name}\"" for i, name in enumerate(classes))
    (output / "data.yaml").write_text(
        f"path: {output.resolve()}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\ntask: detect\nnc: {len(classes)}\nnames:\n{names}\n",
        encoding="utf-8",
    )
    (output / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    (output / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def validate_dataset(output: Path, expected_boxes: int, classes: list[str], expected_images: int) -> dict:
    hashes, errors, class_counts = {}, [], {split: Counter() for split in SPLITS}
    summary = {}

    for split in SPLITS:
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        images, labels = sorted(image_dir.glob("*")), sorted(label_dir.glob("*.txt"))
        image_stems, label_stems = {p.stem for p in images}, {p.stem for p in labels}
        hashes[split] = {image_hash(path): path.name for path in images}
        errors += [f"missing label: {p}" for p in images if p.stem not in label_stems]
        errors += [f"missing image: {p}" for p in labels if p.stem not in image_stems]

        boxes = 0
        for label in labels:
            for line_no, line in enumerate(label.read_text().splitlines(), 1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"bad line: {label}:{line_no}")
                    continue
                class_id, values = int(parts[0]), list(map(float, parts[1:]))
                bad_class = class_id < 0 or class_id >= len(classes)
                bad_box = any(v < 0 or v > 1 for v in values) or values[2] <= 0 or values[3] <= 0
                if bad_class or bad_box:
                    errors.append(f"bad bbox: {label}:{line_no}")
                boxes += 1
                class_counts[split][class_id] += 1

        summary[split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": boxes,
            "classes_present": len(class_counts[split]),
        }

    duplicate_pairs = []
    split_names = list(SPLITS)
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            duplicate_pairs += [
                [a, name, b, hashes[b][digest]]
                for digest, name in hashes[a].items()
                if digest in hashes[b]
            ]

    total_boxes = sum(item["boxes"] for item in summary.values())
    targets = {
        "val": round(expected_images * SPLITS["val"]),
        "test": round(expected_images * SPLITS["test"]),
    }
    targets["train"] = expected_images - targets["val"] - targets["test"]
    distribution = []
    max_ratio_error = 0.0
    classes_with_boxes = 0
    for class_id, name in enumerate(classes):
        total = sum(class_counts[s][class_id] for s in SPLITS)
        if total > 0:
            classes_with_boxes += 1
        row = {"id": class_id, "class": name, "total": total}
        for split, ratio in SPLITS.items():
            row[split] = class_counts[split][class_id]
            if total == 0:
                pct = 0.0
            else:
                pct = class_counts[split][class_id] / total * 100
                max_ratio_error = max(max_ratio_error, abs(pct - ratio * 100))
            row[f"{split}_pct"] = round(pct, 2)
        distribution.append(row)

    checks = {
        "image_split_ok": all(summary[s]["images"] == targets[s] for s in SPLITS),
        "label_count_ok": all(summary[s]["labels"] == summary[s]["images"] for s in SPLITS),
        "box_count_ok": total_boxes == expected_boxes,
        "no_label_errors": not errors,
        "no_duplicate_hash_between_splits": not duplicate_pairs,
    }
    validation = {
        "summary": summary,
        "image_targets": targets,
        "output_classes": len(classes),
        "classes_with_boxes": classes_with_boxes,
        "checks": checks,
        "max_class_ratio_error_pct": round(max_ratio_error, 3),
        "errors": errors,
        "duplicate_hashes_between_splits": len(duplicate_pairs),
        "duplicate_pairs": duplicate_pairs,
        "class_distribution": distribution,
    }
    (output / "validation_report.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if not all(checks.values()):
        raise RuntimeError(f"Validation failed. See {output / 'validation_report.json'}")
    return validation


def main() -> None:
    args = parse_args()
    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    images, annotations, categories = data["images"], data["annotations"], data["categories"]
    classes, cat_to_cls, class_mapping = build_class_mapping(
        categories,
        annotations,
        args.class_mode,
        args.min_category_count,
    )
    category_by_id = {category["id"]: category for category in categories}
    annotation_category_ids = {ann["category_id"] for ann in annotations}
    missing_category_ids = annotation_category_ids - set(category_by_id)
    if missing_category_ids:
        raise ValueError(f"Annotations reference unknown categories: {sorted(missing_category_ids)}")

    annotations_by_image = defaultdict(list)
    for ann in annotations:
        annotations_by_image[ann["image_id"]].append(ann)

    units, total_counts = make_units(images, annotations_by_image, cat_to_cls, args.data_root)
    split_by_image = split_units(units, total_counts, len(images), args.seed, len(classes))
    prepare_output(args.output, args.overwrite)

    report = {
        "settings": {
            "split": SPLITS,
            "seed": args.seed,
            "class_mode": args.class_mode,
            "min_category_count": args.min_category_count,
        },
        "source": {
            "images": len(images),
            "annotations": len(annotations),
            "categories": len(categories),
        },
        "summary": Counter(output_classes=len(classes), written_bboxes=0, dropped_bboxes=0, clamped_bboxes=0),
        "class_counts": {split: Counter() for split in SPLITS},
        "dropped_category_counts": Counter(),
    }

    for image in images:
        split = split_by_image[image["id"]]
        src = args.data_root / image["file_name"]
        if not src.exists() or src.suffix not in IMAGE_SUFFIXES:
            report["summary"]["missing_or_unsupported_images"] += 1
            continue
        name = safe_stem(image["file_name"]) + src.suffix.lower()
        shutil.copy2(src, args.output / "images" / split / name)

        lines = []
        for ann in annotations_by_image[image["id"]]:
            class_id = cat_to_cls.get(ann["category_id"])
            if class_id is None:
                report["summary"]["dropped_bboxes"] += 1
                report["dropped_category_counts"][category_by_id[ann["category_id"]]["name"]] += 1
                continue
            box = yolo_bbox(ann["bbox"], image["width"], image["height"], report["summary"])
            if box is None:
                continue
            lines.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in box))
            report["summary"]["written_bboxes"] += 1
            report["class_counts"][split][classes[class_id]] += 1
        (args.output / "labels" / split / f"{Path(name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        report["summary"][f"{split}_images"] += 1
        report["summary"][f"{split}_labels"] += 1

    report["summary"] = dict(report["summary"])
    report["class_counts"] = {split: dict(counts) for split, counts in report["class_counts"].items()}
    report["dropped_category_counts"] = dict(report["dropped_category_counts"])
    write_metadata(args.output, classes, class_mapping, report)
    validation = validate_dataset(
        args.output,
        expected_boxes=report["summary"]["written_bboxes"],
        classes=classes,
        expected_images=len(images),
    )
    report["validation"] = validation["checks"]
    write_metadata(args.output, classes, class_mapping, report)

    print(json.dumps({"conversion": report["summary"], "validation": validation["checks"]}, indent=2))


if __name__ == "__main__":
    main()
