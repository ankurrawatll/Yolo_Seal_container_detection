import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def find_images(images_dir: Path) -> List[Path]:
    supported_exts = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files: List[Path] = []
    for ext in supported_exts:
        image_files.extend(sorted(images_dir.glob(f"*{ext}")))
    return image_files


def parse_yolo_label_line(line: str) -> Tuple[int, float, float, float, float]:
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError("Label line must have 5 values: class x y w h")
    cls = int(float(parts[0]))
    x, y, w, h = map(float, parts[1:])
    return cls, x, y, w, h


def draw_box(img: np.ndarray, box: Tuple[int, int, int, int], color: Tuple[int, int, int], thickness: int = 2, label: str = "") -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, max(0, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def normalized_to_xyxy(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    cx = x * img_w
    cy = y * img_h
    bw = w * img_w
    bh = h * img_h
    x1 = int(round(max(0, cx - bw / 2)))
    y1 = int(round(max(0, cy - bh / 2)))
    x2 = int(round(min(img_w - 1, cx + bw / 2)))
    y2 = int(round(min(img_h - 1, cy + bh / 2)))
    return x1, y1, x2, y2


def make_grid(images: List[np.ndarray], cols: int = 4, pad: int = 4, bg_color: Tuple[int, int, int] = (30, 30, 30)) -> np.ndarray:
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    # Resize all to the first image size
    h0, w0 = images[0].shape[:2]
    resized = [cv2.resize(im, (w0, h0)) for im in images]
    rows = math.ceil(len(resized) / cols)
    grid_h = rows * h0 + (rows + 1) * pad
    grid_w = cols * w0 + (cols + 1) * pad
    grid = np.full((grid_h, grid_w, 3), bg_color, dtype=np.uint8)
    for idx, im in enumerate(resized):
        r = idx // cols
        c = idx % cols
        y = pad + r * (h0 + pad)
        x = pad + c * (w0 + pad)
        grid[y : y + h0, x : x + w0] = im
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize YOLO-format dataset annotations and sanity-check")
    parser.add_argument("--dataset-root", type=str, default="Dataset", help="Root folder containing images/ and labels/")
    parser.add_argument("--images-dir", type=str, default=None, help="Override images dir. Defaults to <dataset-root>/images")
    parser.add_argument("--labels-dir", type=str, default=None, help="Override labels dir. Defaults to <dataset-root>/labels")
    parser.add_argument("--samples", type=int, default=32, help="Number of sample images to annotate and save")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default=None, help="Output dir for previews; default <dataset-root>/preview")
    parser.add_argument("--thickness", type=int, default=2)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    images_dir = Path(args.images_dir) if args.images_dir else dataset_root / "images"
    labels_dir = Path(args.labels_dir) if args.labels_dir else dataset_root / "labels"
    out_dir = Path(args.out_dir) if args.out_dir else dataset_root / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    all_images = find_images(images_dir)
    if len(all_images) == 0:
        print(f"No images found in {images_dir}")
        return

    # Dataset stats
    images_with_missing_label: List[Path] = []
    total_boxes = 0
    invalid_lines = 0
    classes_seen: Dict[int, int] = {}

    # Build sample set
    sample_images = all_images.copy()
    rng.shuffle(sample_images)
    sample_images = sample_images[: max(1, min(args.samples, len(sample_images)))]

    annotated_for_grid: List[np.ndarray] = []

    for img_path in sample_images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"WARNING: Could not read image: {img_path}")
            continue
        h, w = img.shape[:2]
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            images_with_missing_label.append(img_path)
        else:
            txt = label_path.read_text(encoding="utf-8").strip()
            if txt:
                for li, line in enumerate(txt.splitlines()):
                    try:
                        cls, x, y, bw, bh = parse_yolo_label_line(line)
                        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= bw <= 1 and 0 <= bh <= 1):
                            invalid_lines += 1
                            continue
                        classes_seen[cls] = classes_seen.get(cls, 0) + 1
                        x1, y1, x2, y2 = normalized_to_xyxy(x, y, bw, bh, w, h)
                        draw_box(img, (x1, y1, x2, y2), (0, 200, 0), args.thickness, label=f"cls:{cls}")
                        total_boxes += 1
                    except Exception:
                        invalid_lines += 1
            # else: empty label file means background image
        # Save annotated image
        out_img_path = out_dir / img_path.name
        cv2.imwrite(str(out_img_path), img)
        annotated_for_grid.append(img)

    # Write summary
    num_missing = len(images_with_missing_label)
    summary_lines = [
        f"Total images: {len(all_images)}",
        f"Sampled images: {len(sample_images)}",
        f"Images missing a label file: {num_missing}",
        f"Total boxes (in samples): {total_boxes}",
        f"Invalid label lines (in samples): {invalid_lines}",
        f"Classes seen (in samples): {classes_seen}",
    ]
    (out_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))

    # Save grid
    if annotated_for_grid:
        # Normalize sizes for grid: resize to max width 640 for visibility
        target_w = 640
        resized = []
        for im in annotated_for_grid:
            h, w = im.shape[:2]
            scale = target_w / max(1, w)
            resized.append(cv2.resize(im, (target_w, int(round(h * scale)))))
        grid = make_grid(resized, cols=4)
        cv2.imwrite(str(out_dir / "preview_grid.jpg"), grid)
        print(f"Saved previews to: {out_dir}")


if __name__ == "__main__":
    main()
