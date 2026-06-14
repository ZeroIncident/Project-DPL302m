# TACO YOLO Detect Commands

## 0. Setup

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python ultralytics torch torchvision opencv-python
```

## 1. TACO -> YOLO

```bash
.venv/bin/python scripts/create_taco_yolo_detect.py --overwrite
```

## 2. Check Convert / Split

```bash
.venv/bin/python -m json.tool dataset_yolo_detect_60_801010/validation_report.json
```

```bash
.venv/bin/python -m json.tool dataset_yolo_detect_60_801010/conversion_report.json
```

## 3. Train

```bash
.venv/bin/python train_yolo_detect_mac.py --device mps
```

CPU fallback:

```bash
.venv/bin/python train_yolo_detect_mac.py --device cpu
```

## 4. Test Final Model

```bash
.venv/bin/yolo detect val model=output_kaggle/weights/best.pt data=dataset_yolo_detect_60_801010/data.yaml split=test imgsz=1024 device=mps project=runs/detect name=val_test exist_ok=True
```

CPU fallback:

```bash
.venv/bin/yolo detect val model=output_kaggle/weights/best.pt data=dataset_yolo_detect_60_801010/data.yaml split=test imgsz=1024 device=cpu project=runs/detect name=val_test exist_ok=True
```

## 5. Video Demo

```bash
.venv/bin/python demo_video_yolo_detect.py \
  --source /path/to/video.mp4 \
  --weights output_kaggle/weights/best.pt \
  --device mps \
  --imgsz 640 \
  --conf 0.25 \
  --output demo_outputs/trash_detect_demo.mp4
```

Webcam:

```bash
python dpl/demo_video_yolo_detect.py `
  --source 0 `
  --weights output_kaggle/weights/best.pt `
  --device mps `
  --show `
  --output demo_outputs/webcam_detect_demo.mp4
```
## 6. Dataset

https://github.com/pedropro/TACO
