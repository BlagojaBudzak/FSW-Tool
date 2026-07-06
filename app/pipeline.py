"""
PIPELINE CONTROLLER
===================
Orchestrates the workflow, separating UI from calculation logic.
"""
import os
import sys
import zipfile
import glob
import json
from pathlib import Path
from datetime import datetime
import cv2

from inference import (
    FSWPredictor, compute_measurements, evaluate_spec, draw_annotations
)
from report import write_excel_from_yaml, load_excel_map


# ── Resource path helper ───────────────────────────────────────────────
def user_data_path(filename: str) -> str:
    if hasattr(sys, "_MEIPASS"):
        exe_dir = os.path.dirname(sys.executable)
    else:
        exe_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(exe_dir, filename)


CHECKPOINT_DIR = user_data_path("../Utilities/checkpoints_v4")
EXCEL_TEMPLATE = user_data_path("../template.xlsm")
EXCEL_MAP_FILE = user_data_path("../configs/excel_map.yaml")
OUTPUT_DIR = user_data_path("../Utilities/results")


def run_weld_pipeline(zip_path: str, progress_callback):
    """
    Orchestrates the FSW measurement process.
    Updates the GUI through the progress_callback hook.
    """

    out_dir = Path(OUTPUT_DIR) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir / "annotated_images"
    ann_dir.mkdir()

    # 1. Unzip
    progress_callback(5, "Unzipping images...")
    unzip_dir = out_dir / "unzipped"
    unzip_dir.mkdir()
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(unzip_dir)

    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    img_files = [f for f in unzip_dir.rglob("*") if f.suffix.lower() in img_exts]
    total = len(img_files)

    if total == 0:
        raise ValueError("No images found in zip file.")

    # 2. Setup AI
    progress_callback(10, f"Loading model... ({total} images found)")
    ckpts = glob.glob(f"{CHECKPOINT_DIR}/*.ckpt")
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in:\n{CHECKPOINT_DIR}")

    best_ckpt = min(ckpts, key=lambda p: float(p.split("val_loss=")[-1].replace(".ckpt", "")))
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = FSWPredictor(best_ckpt, device=device)

    # 3. Process Images
    results = []
    for i, img_file in enumerate(img_files):
        pct = 15 + int(75 * i / total)
        progress_callback(pct, f"Processing {img_file.name}  [{i + 1}/{total}]")

        weld_id = img_file.stem
        img_bgr = cv2.imread(str(img_file))
        if img_bgr is None: continue

        keypoints = predictor.predict(img_bgr)
        measurements = compute_measurements(keypoints)
        status = evaluate_spec(measurements)
        annotated = draw_annotations(img_bgr, keypoints, measurements, weld_id)

        ann_path = ann_dir / f"{weld_id}_annotated.jpg"
        cv2.imwrite(str(ann_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])

        results.append({
            "weld_id": weld_id,
            "image_file": str(img_file),
            "annotated": str(ann_path),
            "measurements": measurements,
            "status": status,
            "keypoints": {k: list(v) for k, v in keypoints.items()},
        })

    # 4. Save JSON
    json_path = out_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # 5. Export Excel
    progress_callback(92, "Writing Excel report...")
    excel_map = load_excel_map(EXCEL_MAP_FILE)

    ann_images = {}
    for r in results:
        img = cv2.imread(r["annotated"])
        if img is not None:
            ann_images[r["weld_id"]] = img

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_out = str(out_dir / f"FSW_results_{timestamp}.xlsx")

    write_excel_from_yaml(results, EXCEL_TEMPLATE, excel_out, ann_images, excel_map)

    progress_callback(100, f"Done! {total} welds processed.")
    return results, out_dir