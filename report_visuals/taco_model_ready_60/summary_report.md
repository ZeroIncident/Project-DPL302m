# TACO Model-Ready Dataset Visual Report

## Key Takeaways

- The source TACO data contains **1,500 images**, **4,784 bounding boxes**, and **60 raw categories**.
- The conversion writes **4,784/4,784 boxes** into YOLO format and keeps the original **60 TACO classes**.
- The split contains **1,200 train**, **150 validation**, and **150 test** images.
- **59** classes have at least one annotation; zero-box source classes remain in `data.yaml` names for id stability.
- Annotation density averages **3.19 objects/image** with a median bounding box area of **0.350%** of image area.

## Figures

### 01 Dataset Readiness Overview

A compact factual overview of source size, converted labels, 60-class output, and split volume.

![01_dataset_readiness_overview](01_dataset_readiness_overview.png)

### 02 Raw Taco Distribution

The complete 60-class TACO distribution with source supercategory volume for context.

![02_raw_taco_distribution](02_raw_taco_distribution.png)

### 04 Converted Class Balance

Per-class train, validation, and test box counts for the 60-class YOLO dataset.

![04_converted_class_balance](04_converted_class_balance.png)

### 05 Annotation Density And Box Scale

Object density and box scale summarize detection difficulty in the source annotations.

![05_annotation_density_and_box_scale](05_annotation_density_and_box_scale.png)

### 07 Scene Background Context

Scene labels show varied visual contexts in the underlying image collection.

![07_scene_background_context](07_scene_background_context.png)

## Reproducibility

Run from the repository root:

```bash
.venv/bin/python scripts/visualize_taco_model_ready.py
```

To export both PNG and PDF figures:

```bash
.venv/bin/python scripts/visualize_taco_model_ready.py --formats png pdf
```
