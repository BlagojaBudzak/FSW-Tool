"""
REPORT MODULE
=============
Strictly handles reading YAML mapping and writing data/images to the
Excel template. Keeps export logic completely decoupled from AI.
"""
from pathlib import Path
import yaml
import cv2
import numpy as np
import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import PatternFill, Font
from io import BytesIO
from PIL import Image as PILImage
import warnings

# Suppress openpyxl warnings about unsupported extensions/shapes in the template
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

def load_excel_map(yaml_path: str) -> dict:
    """Load cell mapping from YAML."""
    p = Path(yaml_path)
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f)
    else:
        print(f"  ⚠ No excel_map.yaml found at {yaml_path}")
        return {}

def _get_safe_anchor(ws, cell_addr: str) -> str:
    """Return anchor cell of a merged range, or cell itself if not merged."""
    from openpyxl.utils import column_index_from_string, get_column_letter
    import re
    m = re.match(r"([A-Z]+)(\d+)", cell_addr)
    if not m:
        return cell_addr
    col_idx = column_index_from_string(m.group(1))
    row     = int(m.group(2))
    for mr in ws.merged_cells.ranges:
        if mr.min_row <= row <= mr.max_row and mr.min_col <= col_idx <= mr.max_col:
            return f"{get_column_letter(mr.min_col)}{mr.min_row}"
    return cell_addr

def _embed_image(
        wb, ws, image_bgr: np.ndarray,
        cell_addr: str,
        max_width: int = 240,
        max_height: int = 220
):
    """Resizes and anchors an image to fit within a specific cell area."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(image_rgb)
    pil_img.thumbnail((max_width, max_height), PILImage.LANCZOS)

    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)

    xl_img = XLImage(buf)
    ws.add_image(xl_img, cell_addr)

def write_excel_from_yaml(
    results: list,
    template_path: str,
    output_path: str,
    annotated_images: dict,
    excel_map: dict
):
    """
    Fill the Excel template with measurements and embed annotated images.
    Strictly uses the excel_map.yaml to place data.
    """
    if Path(template_path).exists():
        wb = openpyxl.load_workbook(template_path)
    else:
        wb = openpyxl.Workbook()

    ws = wb.active

    green_fill = PatternFill("solid", fgColor="C6EFCE")
    red_fill   = PatternFill("solid", fgColor="FFC7CE")
    red_font   = Font(color="9C0006", bold=True)

    if not excel_map:
        wb.save(output_path)
        return

    for result in results:
        weld_id = result["weld_id"]
        measurements = result["measurements"]
        status = result["status"]

        clean_key = weld_id.split("_")[-1]
        weld_map = excel_map.get(weld_id) or excel_map.get(clean_key)

        if not weld_map:
            continue

        for param, cell_ref in weld_map.items():
            if param == "image":
                continue

            if "!" in str(cell_ref):
                sheet_name, cell_addr = cell_ref.split("!")
                target_ws = wb[sheet_name.strip("'")] if sheet_name.strip("'") in wb.sheetnames else ws
            else:
                cell_addr, target_ws = cell_ref, ws

            val_um = measurements.get(param)
            if val_um is not None:
                val_mm = val_um / 1000.0
                anchor = _get_safe_anchor(target_ws, cell_addr)
                cell = target_ws[anchor]
                cell.value = round(val_mm, 3)

                if status.get(param) == "FAIL":
                    cell.fill = red_fill
                    cell.font = red_font
                else:
                    cell.fill = green_fill

        if "image" in weld_map and weld_id in annotated_images:
            img_ref = weld_map["image"]
            sheet_name, cell_addr = img_ref.split("!") if "!" in str(img_ref) else (None, img_ref)
            target_ws = wb[sheet_name.strip("'")] if sheet_name and sheet_name.strip("'") in wb.sheetnames else ws

            safe_anchor = _get_safe_anchor(target_ws, cell_addr)
            _embed_image(wb, target_ws, annotated_images[weld_id],
                         cell_addr=safe_anchor, max_width=303, max_height=220)

    wb.save(output_path)