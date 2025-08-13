import io
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import streamlit as st
from PIL import Image


def to_bgr(image: np.ndarray) -> np.ndarray:
    # PIL gives RGB; ultralytics accepts numpy in RGB or PIL; plotting returns BGR
    return image[:, :, ::-1]


@st.cache_resource(show_spinner=False)
def load_model(weights_path: str, device: str):
    from ultralytics import YOLO

    model = YOLO(weights_path)
    kwargs = {}
    if device:
        kwargs["device"] = device
    # warmup small tensor to speed first run a bit
    try:
        model.predict(source=np.zeros((32, 32, 3), dtype=np.uint8), imgsz=32, conf=0.5, iou=0.5, verbose=False, **kwargs)
    except Exception:
        pass
    return model


def write_yolo_txt_for_result(res, include_conf: bool = True) -> str:
    lines: List[str] = []
    if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
        cls_list = res.boxes.cls.cpu().numpy().astype(int)
        conf_list = res.boxes.conf.cpu().numpy() if hasattr(res.boxes, "conf") else None
        xywhn = res.boxes.xywhn.cpu().numpy()
        for i, (cls_id, (x, y, w, h)) in enumerate(zip(cls_list, xywhn)):
            if include_conf and conf_list is not None:
                lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {float(conf_list[i]):.6f}")
            else:
                lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> None:
    st.set_page_config(page_title="Seal Detector - YOLOv8", layout="wide")
    st.title("Seal Detector - YOLOv8 Manual Upload")

    default_weights = str(Path(r"C:\\Users\\Ankur Rawat\\Desktop\\icd dataset\\runs\\detect\\train_yolov8s_seal\\weights\\best.pt"))

    with st.sidebar:
        st.header("Model & Settings")
        weights_path = st.text_input("Weights (.pt) path", value=default_weights)
        device = st.selectbox("Device", options=["", "cpu", "0", "1"], index=2, help="Empty=auto")
        conf = st.slider("Confidence", 0.0, 1.0, 0.25, 0.01)
        iou = st.slider("IoU", 0.1, 1.0, 0.5, 0.01)
        imgsz = st.select_slider("Image size", options=[320, 416, 512, 640, 736, 800], value=640)
        max_det = st.number_input("Max detections", min_value=1, max_value=2000, value=300, step=1)
        line_thickness = st.number_input("Line thickness", min_value=1, max_value=8, value=2, step=1)
        save_conf = st.checkbox("Include conf in labels (.txt)", value=True)

    uploaded = st.file_uploader(
        "Upload one or more images", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True
    )

    if not weights_path:
        st.info("Enter a path to your trained weights.")
        return

    weights_file = Path(weights_path)
    if not weights_file.exists():
        st.warning("Weights file not found. Please check the path.")
        return

    if uploaded:
        try:
            model = load_model(weights_path, device)
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return

        all_zip_buf = io.BytesIO()
        with zipfile.ZipFile(all_zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            cols = st.columns(2)
            for idx, file in enumerate(uploaded):
                try:
                    pil_img = Image.open(file).convert("RGB")
                except Exception:
                    st.error(f"Could not read image: {file.name}")
                    continue

                np_img = np.array(pil_img)  # RGB

                results = model.predict(
                    source=np_img,
                    imgsz=int(imgsz),
                    conf=float(conf),
                    iou=float(iou),
                    max_det=int(max_det),
                    save=False,
                    verbose=False,
                    device=None if device == "" else device,
                    line_thickness=int(line_thickness),
                )
                res = results[0]

                # Annotated image
                plotted_bgr = res.plot(line_width=int(line_thickness))
                plotted_rgb = plotted_bgr[:, :, ::-1]

                # YOLO labels text
                yolo_txt = write_yolo_txt_for_result(res, include_conf=save_conf)

                # Layout
                with cols[idx % 2]:
                    st.subheader(file.name)
                    st.image(plotted_rgb, caption="Annotated", use_column_width=True)

                    # Detection summary table
                    if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
                        import pandas as pd

                        cls_list = res.boxes.cls.cpu().numpy().astype(int)
                        conf_list = (
                            res.boxes.conf.cpu().numpy().round(4) if hasattr(res.boxes, "conf") else np.array([])
                        )
                        xyxy = res.boxes.xyxy.cpu().numpy().round(1)
                        rows = []
                        for i, cls_id in enumerate(cls_list):
                            conf_val = float(conf_list[i]) if conf_list.size else None
                            x1, y1, x2, y2 = map(float, xyxy[i].tolist())
                            rows.append({
                                "class": int(cls_id),
                                "conf": conf_val,
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                            })
                        df = pd.DataFrame(rows)
                        st.dataframe(df, use_container_width=True, hide_index=True)
                    else:
                        st.caption("No detections.")

                    # Downloads: annotated image and label txt
                    img_buf = io.BytesIO()
                    Image.fromarray(plotted_rgb).save(img_buf, format="JPEG", quality=95)
                    img_buf.seek(0)
                    st.download_button(
                        label="Download annotated image",
                        data=img_buf,
                        file_name=f"{Path(file.name).stem}_pred.jpg",
                        mime="image/jpeg",
                    )

                    txt_bytes = yolo_txt.encode("utf-8")
                    st.download_button(
                        label="Download labels (.txt)",
                        data=txt_bytes,
                        file_name=f"{Path(file.name).stem}.txt",
                        mime="text/plain",
                    )

                # Add to zip
                zf.writestr(f"{Path(file.name).stem}_pred.jpg", img_buf.getvalue())
                zf.writestr(f"{Path(file.name).stem}.txt", txt_bytes)

        all_zip_buf.seek(0)
        st.download_button(
            label="Download all as ZIP",
            data=all_zip_buf,
            file_name="predictions.zip",
            mime="application/zip",
            use_container_width=True,
        )

    else:
        st.info("Upload images to run inference.")


if __name__ == "__main__":
    main()
