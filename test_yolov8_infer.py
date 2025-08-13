import argparse
from pathlib import Path
from typing import List

import numpy as np


def collect_sources(source: str) -> str:
    # Ultralytics can accept a single image path, directory, glob, or txt list directly
    # so we just return the string unchanged after basic existence tips.
    p = Path(source)
    if not (p.exists() or any(ch in source for ch in ["*", "?", ".txt"])):
        raise FileNotFoundError(f"Source not found or unsupported format: {source}")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference with a trained model and export results")
    parser.add_argument(
        "--weights",
        type=str,
        default=r"C:\\Users\\Ankur Rawat\\Desktop\\icd dataset\\runs\\detect\\train_yolov8s_seal\\weights\\best.pt",
        help="Path to trained weights .pt",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="Dataset/images",
        help="Image path, directory, glob pattern, or txt with paths",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None, help="'cpu' or GPU index like '0'")
    parser.add_argument("--project", type=str, default="runs/predict")
    parser.add_argument("--name", type=str, default="yolov8s_seal_test")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--line-thickness", type=int, default=2)
    parser.add_argument("--save-txt", action="store_true", help="Save results to *.txt in YOLO format")
    parser.add_argument("--save-conf", action="store_true", help="Save confidences in labels/txt")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception:
        raise SystemExit(
            "Ultralytics not installed. Run: pip install -r requirements.txt (and install torch per your CUDA/CPU)"
        )

    source = collect_sources(args.source)

    model = YOLO(args.weights)

    predict_kwargs = {
        "source": source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "project": args.project,
        "name": args.name,
        "save": True,
        "save_txt": args.save_txt,
        "save_conf": args.save_conf,
        "max_det": args.max_det,
        "line_thickness": args.line_thickness,
        "verbose": False,
    }
    if args.device is not None:
        predict_kwargs["device"] = args.device

    results = model.predict(**predict_kwargs)

    # Determine save dir (actual) from results if available
    save_dir = None
    if isinstance(results, list) and len(results) > 0 and hasattr(results[0], "save_dir"):
        save_dir = Path(results[0].save_dir)
    else:
        save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Summarize detections into CSV
    # Columns: image, class_id, confidence, x1, y1, x2, y2, width, height
    rows: List[str] = ["image,class_id,confidence,x1,y1,x2,y2,width,height"]

    for res in results:
        img_path = getattr(res, "path", None) or getattr(res, "orig_img", None)
        img_w = getattr(res, "orig_shape", (0, 0))[1] if hasattr(res, "orig_shape") else 0
        img_h = getattr(res, "orig_shape", (0, 0))[0] if hasattr(res, "orig_shape") else 0
        if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
            cls_list = res.boxes.cls.cpu().numpy().astype(int)
            conf_list = res.boxes.conf.cpu().numpy()
            xyxy = res.boxes.xyxy.cpu().numpy()
            for (cls_id, conf, box) in zip(cls_list, conf_list, xyxy):
                x1, y1, x2, y2 = map(float, box.tolist())
                rows.append(
                    f"{img_path},{cls_id},{conf:.4f},{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f},{img_w},{img_h}"
                )
        else:
            # No detections: still record the image line with blanks
            rows.append(f"{img_path},,, , , , ,{img_w},{img_h}")

    (save_dir / "predictions.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    print(f"Saved predictions to: {save_dir}")
    print(f"- Annotated images: {save_dir}")
    if args.save_txt:
        print(f"- YOLO label texts: {save_dir / 'labels'}")
    print(f"- CSV summary: {save_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
