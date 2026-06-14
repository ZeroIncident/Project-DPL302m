# CELL 1 - cai dung torch cho GPU P100
!pip uninstall -y -q torch torchvision torchaudio ultralytics ray
!pip install -q --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
!pip install -q --force-reinstall numpy==1.26.4 pillow==11.3.0
!pip install -q --no-cache-dir ultralytics==8.3.40 ultralytics-thop --no-deps

# Sau khi CELL 1 xong: Restart Session/Kernel, roi chay CELL 2.


# CELL 2 - train
from pathlib import Path
import torch
from ultralytics import YOLO

DATA_YAML = "/kaggle/input/your-dataset/dataset_yolo_detect_60_801010/data.yaml"

MODEL = "yolo11n.pt"
EPOCHS = 100
PATIENCE = 30
IMGSZ = 1024
BATCH = 16

src = Path(DATA_YAML)
fixed = Path("/kaggle/working/data_fixed.yaml")

lines = src.read_text().splitlines()
out = []
has_path = False
for line in lines:
    if line.strip().startswith("path:"):
        out.append(f"path: {src.parent}")
        has_path = True
    else:
        out.append(line)
if not has_path:
    out.insert(0, f"path: {src.parent}")
fixed.write_text("\n".join(out) + "\n")

print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
device = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
print("device:", device)

model = YOLO(MODEL)
model.train(
    data=str(fixed),
    task="detect",
    epochs=EPOCHS,
    patience=PATIENCE,
    imgsz=IMGSZ,
    batch=BATCH,
    device=device,
    workers=2,
    project="/kaggle/working/runs/detect",
    name="taco_60class_801010",
    exist_ok=True,
)

print("best weights:", "/kaggle/working/runs/detect/taco_60class_801010/weights/best.pt")


# CELL 3 - zip folder de tai ve
!cd /kaggle/working/runs/detect && zip -qr /kaggle/working/taco_60class_801010.zip taco_60class_801010
