# TACO Trash Detection Demo

The demo supports checkpoints trained with:

- YOLO11n
- YOLO11s
- RT-DETR-L

The script automatically detects the model type. It uses Apple MPS when
available, otherwise CUDA when the installed PyTorch build supports it, and
otherwise CPU. The first run downloads Python 3.12 and the dependencies locked
in `demo_detect.py.lock`; later runs reuse the local cache.

## 1. Install uv

### macOS

Open Terminal and run:

```bash
curl -LsSf https://astral.sh/uv/0.11.28/install.sh | sh
```

Close and reopen Terminal, then check:

```bash
uv --version
```

### Windows

Open PowerShell and run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/0.11.28/install.ps1 | iex"
```

Close and reopen PowerShell, then check:

```powershell
uv --version
```



## 2. Open the project folder

macOS example:

```bash
cd /path/to/DPL-PROJECT
```

Windows example:

```powershell
cd C:\path\to\DPL-PROJECT
```



## 3. Install Python and libraries into the project

Run this once inside the project folder:

```text
uv sync
```

`uv` reads `pyproject.toml`, installs Python 3.12 when needed, creates the local
`.venv` folder, and installs all required libraries into it. You do not need to
activate `.venv` or run `pip install` manually.

Check the installation:

```text
uv run python -c "import torch, ultralytics; print('Installation successful')"
```



## 4. Generate the YOLO dataset

Place the TACO images under `data/` and keep the annotations at
`data/annotations.json`, then run:

```text
uv run scripts/create_taco_yolo_detect.py --overwrite
```

This creates `dataset_yolo_detect_6_801010/` with six classes and the fixed
80% train, 10% validation, and 10% test split. `--overwrite` replaces an
existing generated dataset with the same name.

## 5. Visualize the dataset

```text
uv run scripts/visualize_taco_model_ready.py
```

The images are saved under `report_visuals/taco_model_ready_6/`.

## 6. Run the test

The command format is:

```text
uv run test_detect.py dataset_yolo_detect_6_801010/data.yaml
```



### Video on macOS

```bash
uv run demo_detect.py train-output/yolo_v11_n/weights/best.pt /path/to/video.mp4
```



### Video on Windows

```powershell
uv run .\demo_detect.py .\train-output\yolo_v11_n\weights\best.pt "C:\path\to\video.mp4"
```



### Webcam on macOS or Windows

```text
uv run demo_detect.py train-output/rtdetr_l/weights/best.pt 0 --show
uv run demo_detect.py train-output/yolo_v11_s/weights/best.pt 0 --show
uv run demo_detect.py train-output/yolo_v11_n/weights/best.pt 0 --show
```

Annotated images and videos are saved automatically under `demo_outputs/`.