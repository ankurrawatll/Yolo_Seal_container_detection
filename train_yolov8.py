import argparse
import random
import sys
from pathlib import Path
from typing import List, Tuple


def find_images(images_dir: Path) -> List[Path]:
    supported_exts = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files: List[Path] = []
    for ext in supported_exts:
        image_files.extend(sorted(images_dir.glob(f"*{ext}")))
    return image_files


def ensure_empty_label_files_for_unlabeled_images(images: List[Path], labels_dir: Path) -> Tuple[int, int]:
    created_count = 0
    missing_after_count = 0
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img_path in images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            # Create empty label file for background images to avoid warnings
            label_path.write_text("", encoding="utf-8")
            created_count += 1
    # Sanity check
    for img_path in images:
        if not (labels_dir / f"{img_path.stem}.txt").exists():
            missing_after_count += 1
    return created_count, missing_after_count


def build_splits(images: List[Path], train_ratio: float, seed: int) -> Tuple[List[Path], List[Path]]:
    rng = random.Random(seed)
    shuffled = images.copy()
    rng.shuffle(shuffled)
    split_index = int(len(shuffled) * train_ratio)
    return shuffled[:split_index], shuffled[split_index:]


def write_split_txt(files: List[Path], outfile: Path) -> None:
    outfile.parent.mkdir(parents=True, exist_ok=True)
    # Write absolute paths to be robust to working directory
    lines = [str(p.resolve()) for p in files]
    outfile.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataset_yaml(train_txt: Path, val_txt: Path, out_yaml: Path) -> None:
    yaml_text = (
        f"train: {train_txt.resolve()}\n"
        f"val: {val_txt.resolve()}\n"
        f"nc: 1\n"
        f"names: ['seal']\n"
    )
    out_yaml.write_text(yaml_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8s on single-class seal dataset")
    parser.add_argument("--dataset-root", type=str, default="Dataset", help="Root folder containing images/ and labels/")
    parser.add_argument("--images-dir", type=str, default=None, help="Override images dir. Defaults to <dataset-root>/images")
    parser.add_argument("--labels-dir", type=str, default=None, help="Override labels dir. Defaults to <dataset-root>/labels")
    parser.add_argument("--train-ratio", type=float, default=0.85, help="Train split ratio (rest is val)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=2, help="Number of dataloader workers (Windows often needs low values)")
    parser.add_argument("--device", type=str, default=None, help="Device selection passed to Ultralytics, e.g. '0' or 'cpu'")
    parser.add_argument("--project", type=str, default="runs/detect", help="Ultralytics project dir")
    parser.add_argument("--name", type=str, default="train_yolov8s_seal", help="Ultralytics run name")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    images_dir = Path(args.images_dir) if args.images_dir else dataset_root / "images"
    labels_dir = Path(args.labels_dir) if args.labels_dir else dataset_root / "labels"

    if not images_dir.exists():
        print(f"ERROR: Images directory not found: {images_dir}", file=sys.stderr)
        sys.exit(1)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 1) Collect images and ensure empty label files exist for unlabeled images
    image_files = find_images(images_dir)
    if len(image_files) == 0:
        print(f"ERROR: No images found in {images_dir}", file=sys.stderr)
        sys.exit(1)

    created, still_missing = ensure_empty_label_files_for_unlabeled_images(image_files, labels_dir)
    print(f"Prepared labels: created {created} empty label files; remaining missing after creation: {still_missing}")

    # 2) Build train/val splits
    train_images, val_images = build_splits(image_files, args.train_ratio, args.seed)
    print(f"Split: train={len(train_images)} images, val={len(val_images)} images")

    splits_dir = dataset_root / "splits"
    train_txt = splits_dir / "train.txt"
    val_txt = splits_dir / "val.txt"
    write_split_txt(train_images, train_txt)
    write_split_txt(val_images, val_txt)

    # 3) Write dataset yaml
    dataset_yaml = dataset_root / "dataset_auto.yaml"
    write_dataset_yaml(train_txt, val_txt, dataset_yaml)
    print(f"Wrote dataset yaml to: {dataset_yaml}")

    # 4) Train with Ultralytics YOLOv8s
    try:
        from ultralytics import YOLO
    except Exception:
        print("ERROR: Failed to import ultralytics. Install dependencies: pip install -r requirements.txt", file=sys.stderr)
        raise

    model = YOLO("yolov8s.pt")
    train_kwargs = {
        "data": str(dataset_yaml.resolve()),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "patience": 20,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    print("Starting training with args:", train_kwargs)
    results = model.train(**train_kwargs)
    print("Training complete. Best metrics:", getattr(results, "results_dict", None))


if __name__ == "__main__":
    main()
