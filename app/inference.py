"""
INFERENCE MODULE
================
Strictly handles AI processing, keypoint extraction, geometric
measurements, and drawing. No GUI or workflow orchestration.
"""
import cv2
import numpy as np
import torch

PIXEL_UM = 16.1   # µm per pixel

# Specification limits
SPEC = {
    "top_penetration_um":   {"min": 3000, "max": None},
    "bot_penetration_um":   {"min": 3000, "max": None},
    "top_misalignment_um":  {"min": None, "max": 1500},
    "bot_misalignment_um":  {"min": None, "max": 1500},
}

# ─────────────────────────────────────────────
# ANNOTATION DRAWING
# ─────────────────────────────────────────────

def draw_annotations(
    image_bgr: np.ndarray,
    keypoints: dict,
    measurements: dict,
    weld_id: str
) -> np.ndarray:
    """
    Draw STRICTLY VERTICAL yellow + cyan lines on the image.
    For each line pair, x is forced to the average of both keypoint x values.
    """
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(2, w // 300)
    dot_r     = max(4, w // 150)

    if "top_yellow_start" in keypoints and "top_yellow_end" in keypoints:
        x = int((keypoints["top_yellow_start"][0] + keypoints["top_yellow_end"][0]) / 2)
        y1 = int(keypoints["top_yellow_start"][1])
        y2 = int(keypoints["top_yellow_end"][1])
        cv2.line(vis, (x, y1), (x, y2), (0, 255, 255), thickness)
        cv2.circle(vis, (x, y1), dot_r, (0, 255, 255), -1)
        cv2.circle(vis, (x, y2), dot_r, (0, 255, 255), -1)

    if "bot_yellow_start" in keypoints and "bot_yellow_end" in keypoints:
        x = int((keypoints["bot_yellow_start"][0] + keypoints["bot_yellow_end"][0]) / 2)
        y1 = int(keypoints["bot_yellow_start"][1])
        y2 = int(keypoints["bot_yellow_end"][1])
        cv2.line(vis, (x, y1), (x, y2), (0, 200, 200), thickness)
        cv2.circle(vis, (x, y1), dot_r, (0, 200, 200), -1)
        cv2.circle(vis, (x, y2), dot_r, (0, 200, 200), -1)

    if "cyan_top" in keypoints and "cyan_bot" in keypoints:
        x = int((keypoints["cyan_top"][0] + keypoints["cyan_bot"][0]) / 2)
        cv2.line(vis, (x, 0), (x, h), (255, 255, 0), thickness)

    cyan_x_draw = None
    if "cyan_top" in keypoints and "cyan_bot" in keypoints:
        cyan_x_draw = int((keypoints["cyan_top"][0] + keypoints["cyan_bot"][0]) / 2)
    elif "cyan_top" in keypoints:
        cyan_x_draw = int(keypoints["cyan_top"][0])
    elif "cyan_bot" in keypoints:
        cyan_x_draw = int(keypoints["cyan_bot"][0])

    if (cyan_x_draw is not None and
            "top_yellow_start" in keypoints and "top_yellow_end" in keypoints
            and "top_misalignment_um" in measurements):
        top_yellow_x = int((keypoints["top_yellow_start"][0] + keypoints["top_yellow_end"][0]) / 2)
        top_yellow_y = int((keypoints["top_yellow_start"][1] + keypoints["top_yellow_end"][1]) / 2)
        cv2.arrowedLine(vis, (top_yellow_x, top_yellow_y), (cyan_x_draw, top_yellow_y),
                        (255, 180, 0), max(1, thickness-1), tipLength=0.15)
        mid_x = (top_yellow_x + cyan_x_draw) // 2
        cv2.putText(vis, f"{measurements['top_misalignment_um']:.0f}um",
                    (mid_x - 30, top_yellow_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.3, h/1800), (255, 180, 0), 1)

    if (cyan_x_draw is not None and
            "bot_yellow_start" in keypoints and "bot_yellow_end" in keypoints
            and "bot_misalignment_um" in measurements):
        bot_yellow_x = int((keypoints["bot_yellow_start"][0] + keypoints["bot_yellow_end"][0]) / 2)
        bot_yellow_y = int((keypoints["bot_yellow_start"][1] + keypoints["bot_yellow_end"][1]) / 2)
        cv2.arrowedLine(vis, (bot_yellow_x, bot_yellow_y), (cyan_x_draw, bot_yellow_y),
                        (0, 180, 255), max(1, thickness-1), tipLength=0.15)
        mid_x = (bot_yellow_x + cyan_x_draw) // 2
        cv2.putText(vis, f"{measurements['bot_misalignment_um']:.0f}um",
                    (mid_x - 30, bot_yellow_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.3, h/1800), (0, 180, 255), 1)

    return vis

# ─────────────────────────────────────────────
# MEASUREMENTS FROM KEYPOINTS
# ─────────────────────────────────────────────

def compute_measurements(keypoints: dict) -> dict:
    m = {}

    if "top_yellow_start" in keypoints and "top_yellow_end" in keypoints:
        dy = abs(keypoints["top_yellow_end"][1] - keypoints["top_yellow_start"][1])
        m["top_penetration_um"] = round(dy * PIXEL_UM, 1)

    if "bot_yellow_start" in keypoints and "bot_yellow_end" in keypoints:
        dy = abs(keypoints["bot_yellow_end"][1] - keypoints["bot_yellow_start"][1])
        m["bot_penetration_um"] = round(dy * PIXEL_UM, 1)

    cyan_x = None
    if "cyan_top" in keypoints and "cyan_bot" in keypoints:
        cyan_x = (keypoints["cyan_top"][0] + keypoints["cyan_bot"][0]) / 2
    elif "cyan_top" in keypoints:
        cyan_x = keypoints["cyan_top"][0]
    elif "cyan_bot" in keypoints:
        cyan_x = keypoints["cyan_bot"][0]

    if cyan_x is not None:
        if "top_yellow_start" in keypoints and "top_yellow_end" in keypoints:
            top_yellow_x = (keypoints["top_yellow_start"][0] + keypoints["top_yellow_end"][0]) / 2
            m["top_misalignment_um"] = round(abs(top_yellow_x - cyan_x) * PIXEL_UM, 1)

        if "bot_yellow_start" in keypoints and "bot_yellow_end" in keypoints:
            bot_yellow_x = (keypoints["bot_yellow_start"][0] + keypoints["bot_yellow_end"][0]) / 2
            m["bot_misalignment_um"] = round(abs(bot_yellow_x - cyan_x) * PIXEL_UM, 1)

    return m

def evaluate_spec(measurements: dict) -> dict:
    status = {}
    overall = "PASS"

    for key, val in measurements.items():
        spec = SPEC.get(key, {})
        mn, mx = spec.get("min"), spec.get("max")
        if (mn is not None and val < mn) or (mx is not None and val > mx):
            status[key] = "FAIL"
            overall = "FAIL"
        else:
            status[key] = "PASS"

    status["overall"] = overall
    return status

# ─────────────────────────────────────────────
# MODEL INFERENCE
# ─────────────────────────────────────────────

class FSWPredictor:
    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"  Loading model from: {checkpoint_path}")
        print(f"  Device: {self.device}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if "state_dict" in checkpoint:
            state_dict = {
                k.replace("model.", "", 1): v
                for k, v in checkpoint["state_dict"].items()
                if k.startswith("model.")
            }
        else:
            state_dict = checkpoint

        try:
            from training.train import FSWKeypointModelV4
            self.model = FSWKeypointModelV4(pretrained=False)
            self.model.load_state_dict(state_dict)
        except ImportError as e:
            raise ImportError(
                "CRITICAL ERROR: Could not import FSWKeypointModelV4. \n"
                "Make sure your 'training' folder (containing train.py) is in the same directory as this script!"
            ) from e

        if self.model:
            self.model.to(self.device)
            self.model.eval()

    def predict(self, image_bgr: np.ndarray) -> dict:
        try:
            # IMPORTANT: This must match where your dataset Utilities are located
            from training.dataset import (
                letterbox, normalize, heatmaps_to_keypoints,
                IMG_W, IMG_H
            )
        except ImportError as e:
            raise ImportError(
                "CRITICAL ERROR: Could not import preprocessing functions from training.dataset. \n"
                "Make sure dataset.py is available!"
            ) from e

        if not self.model:
            return {}

        h, w = image_bgr.shape[:2]
        img_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        img_lb, scale, pad_left, pad_top = letterbox(img_gray, IMG_W, IMG_H)
        img_norm   = normalize(img_lb)
        img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float()
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            heatmaps_raw = self.model(img_tensor)
            heatmaps     = torch.sigmoid(heatmaps_raw)[0]

        keypoints_lb = heatmaps_to_keypoints(
            heatmaps.cpu().numpy(), img_w=IMG_W, img_h=IMG_H
        )

        keypoints_orig = {
            name: ((x - pad_left) / scale, (y - pad_top) / scale)
            for name, (x, y) in keypoints_lb.items()
        }

        if "cyan_top" in keypoints_orig and "cyan_bot" in keypoints_orig:
            cx_avg = (keypoints_orig["cyan_top"][0] + keypoints_orig["cyan_bot"][0]) / 2
            keypoints_orig["cyan_top"] = (cx_avg, keypoints_orig["cyan_top"][1])
            keypoints_orig["cyan_bot"] = (cx_avg, keypoints_orig["cyan_bot"][1])

        return keypoints_orig