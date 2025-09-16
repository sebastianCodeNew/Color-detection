"""
config.py

Central configuration for Color Detection project.
Defines COLOR_DEFINITIONS (HSV ranges + BGR), CV parameters, output directories,
and YOLO & color-processing tuning parameters.
"""

import numpy as np

# --- Color Definitions ---
# Format: "KEY": {
#     "ranges": [{"lower": np.array([h,s,v]), "upper": np.array([h,s,v])}, ...],
#     "bgr": (B, G, R),
#     "name": "Printable Name"
# }
COLOR_DEFINITIONS = {
    "RED": {
        "ranges": [
            {"lower": np.array([0, 70, 50]), "upper": np.array([10, 255, 255])},
            {"lower": np.array([160, 70, 50]), "upper": np.array([180, 255, 255])}
        ],
        "bgr": (0, 0, 255),
        "name": "Red"
    },
    "YELLOW": {
        "ranges": [
            {"lower": np.array([18, 100, 100]), "upper": np.array([35, 255, 255])}
        ],
        "bgr": (0, 255, 255),
        "name": "Yellow"
    },
    "GREEN": {
        "ranges": [
            {"lower": np.array([35, 80, 40]), "upper": np.array([85, 255, 255])}
        ],
        "bgr": (0, 255, 0),
        "name": "Green"
    },
    "BLUE": {
        "ranges": [
            {"lower": np.array([90, 80, 20]), "upper": np.array([130, 255, 255])}
        ],
        "bgr": (255, 0, 0),
        "name": "Blue"
    }
}

# --- CV / contour parameters (used by Classic detector) ---
MIN_CONTOUR_AREA = 300          # minimum area to accept a contour
MAX_CONTOUR_AREA = 50000        # maximum area to accept a contour
EPSILON_FACTOR = 0.02           # for approxPolyDP (shape detection)

# Morphology kernels (can tune)
KERNEL_ERODE = np.ones((3, 3), np.uint8)
KERNEL_DILATE = np.ones((5, 5), np.uint8)

# --- Output directories ---
OUTPUT_DIR = "outputs"
SCREENSHOT_DIR = "screenshots"
VIDEO_DIR = "videos"
CSV_LOG_DIR = "logs"
JSON_LOG_DIR = "json_logs"

# --- Logging / saving frequency ---
LOG_EVERY_N_FRAMES = 30

# --- YOLO / inference / color-detection tuning ---
YOLO_IMG_SIZE = 640          # model input size (reduce to 320/480 for speed)
YOLO_CONF_THRESHOLD = 0.45
YOLO_DEVICE = None           # None -> autodetect in code ('cuda' if available else 'cpu')
YOLO_USE_HALF = True         # use FP16 if device supports it (CUDA)

# Color detection (inside bounding box) tuning (used by YOLO detector)
ROI_DOWNSCALE = 0.5          # downscale ROI before color analysis (speed/accuracy tradeoff)
MIN_COLOR_PIXELS = 30        # minimal number of matching pixels to accept a color
USE_CLAHE_FOR_ROI = True     # apply CLAHE on ROI brightness before HSV / hist analysis

# Safety / operational
MIN_BBOX_SIDE = 8            # skip bbox smaller than this side length (pixels)
