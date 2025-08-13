## YOLO Seal Container Detection

Detect seals in images using Ultralytics YOLO. This repo includes scripts to train, test, and run a simple Streamlit app for manual image uploads.

Visuals below are produced from an example run and included for quick inspection.

### Results at a glance

| Training curves | Confusion matrix |
| --- | --- |
| ![results](runs/detect/train_yolov8s_seal/results.png) | ![cm](runs/detect/train_yolov8s_seal/confusion_matrix.png) |

| Validation prediction | Label overlay |
| --- | --- |
| ![val_pred](runs/detect/train_yolov8s_seal/val_batch0_pred.jpg) | ![labels](runs/detect/train_yolov8s_seal/labels.jpg) |

Additional precision–recall curve:

![pr](runs/detect/train_yolov8s_seal/BoxPR_curve.png)

### Environment

- Python 3.10+
- Install dependencies:

```bash
pip install -r requirements.txt
# Install PyTorch per your system/CUDA: see https://pytorch.org/get-started/locally/
```

### Dataset layout

Place your data under `Dataset/`:

```
Dataset/
  images/   # *.jpg/*.png
  labels/   # *.txt in YOLO format (same stems as images)
```

Unlabeled images are supported; the training script auto-creates empty label files to silence warnings.

### Train

The training script builds splits, writes a minimal dataset YAML, and launches YOLOv8 training.

```bash
python train_yolov8.py \
  --dataset-root Dataset \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device 0
```

Notes:

- On Windows, low dataloader workers are recommended (default `--workers 2`).
- Adjust `--train-ratio` and `--seed` as needed.

### Inference (batch/pipeline)

Runs prediction on a path/glob and exports an annotated set plus a CSV summary.

```bash
python test_yolov8_infer.py \
  --weights runs/detect/train_yolov8s_seal/weights/best.pt \
  --source Dataset/images \
  --imgsz 640 --conf 0.25 --iou 0.5 \
  --save-txt --save-conf
```

Outputs go to `runs/predict/<name>/` (default `yolov8s_seal_test`):

- Annotated images
- Optional YOLO text labels
- `predictions.csv` with per-box rows: `image,class_id,confidence,x1,y1,x2,y2,width,height`

### Streamlit app (manual upload)

Interactive interface for single/multi-image uploads, on-device or CPU.

```bash
streamlit run streamlit_app.py
```

Use the sidebar to point to your trained `best.pt`, then upload images to visualize detections and download annotated outputs and label `.txt` files. A one-click ZIP is provided.

### Files of interest

- `train_yolov8.py` – dataset split + YOLOv8 training launcher
- `test_yolov8_infer.py` – batch inference + CSV export
- `streamlit_app.py` – simple UI for manual testing

### Acknowledgements

Built on Ultralytics YOLO. Refer to their docs for advanced configuration.

### Repository

GitHub: [Yolo_Seal_container_detection](https://github.com/ankurrawatll/Yolo_Seal_container_detection)


