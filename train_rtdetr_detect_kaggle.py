# CELL 1 - cai dung torch cho GPU P100
!pip uninstall -y -q torch torchvision torchaudio ultralytics ray
!pip install -q --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
!pip install -q --force-reinstall numpy==1.26.4 pillow==11.3.0
!pip install -q --no-cache-dir ultralytics==8.3.40 ultralytics-thop --no-deps
!pip install -q --no-cache-dir wandb

# Sau khi CELL 1 xong: Restart Session/Kernel, roi chay CELL 2.


# CELL 2 - train RT-DETR-L
from pathlib import Path
import os
import torch
import wandb
import yaml
from ultralytics import RTDETR
from ultralytics.utils import SETTINGS

DATA_YAML = "/kaggle/input/your-dataset/dataset_yolo_detect_6_801010/data.yaml"

MODEL = "rtdetr-l.pt"
EPOCHS = 100
PATIENCE = 30
IMGSZ = 1024
BATCH = 2
RUN_NAME = f"rtdetr_l_{Path(DATA_YAML).parent.name}"

USE_WANDB = True
WANDB_PROJECT = "taco-trash-detection-comparison"
WANDB_ENTITY = None  # dien team/user W&B neu can, vi du: "my-team"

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

cfg = yaml.safe_load(fixed.read_text())
names = cfg["names"]
if isinstance(names, dict):
    names = [name for _, name in sorted((int(k), v) for k, v in names.items())]
nc = int(cfg.get("nc", len(names)))
assert nc == len(names), f"data.yaml nc={nc}, but names has {len(names)} classes"
print("classes:", nc, names)

print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
device = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
print("device:", device)

if USE_WANDB:
    wandb_key = None
    try:
        from kaggle_secrets import UserSecretsClient

        wandb_key = UserSecretsClient().get_secret("WANDB_API_KEY")
    except Exception as exc:
        print("W&B: chua tim thay Kaggle Secret WANDB_API_KEY, se log offline.")
        print("W&B secret error:", exc)

    if wandb_key:
        wandb.login(key=wandb_key)
    else:
        os.environ["WANDB_MODE"] = "offline"

    SETTINGS.update({"wandb": True})
    wandb_kwargs = {
        "project": WANDB_PROJECT,
        "name": RUN_NAME,
        "config": {
            "data_yaml": str(fixed),
            "model": MODEL,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "imgsz": IMGSZ,
            "batch": BATCH,
            "device": str(device),
            "classes": names,
        },
    }
    if WANDB_ENTITY:
        wandb_kwargs["entity"] = WANDB_ENTITY
    wandb.init(**wandb_kwargs)
else:
    SETTINGS.update({"wandb": False})

model = RTDETR(MODEL)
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
    name=RUN_NAME,
    exist_ok=True,
)

print("best weights:", model.trainer.best)


# CELL 3 - zip folder de tai ve
!cd /kaggle/working/runs/detect && zip -qr /kaggle/working/{RUN_NAME}.zip {RUN_NAME}
