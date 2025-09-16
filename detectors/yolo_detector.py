"""
yolo_detector.py

YOLO-based detector with fast in-bbox color estimation.
Optimizations:
 - device autodetect (CUDA if available)
 - optional FP16 half precision for CUDA
 - configurable model input size (imgsz)
 - fast color detection via HSV masks / counts (no KMeans)
 - ROI downsampling + optional CLAHE for lighting normalization
 - robust support for Ultralytics Results API variants
"""

import os
import time
import datetime
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np

# ultralytics and torch are optional but expected for YOLO mode
try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None  # handled at runtime

try:
    import torch
except Exception:
    torch = None

from utils.config import (
    COLOR_DEFINITIONS,
    YOLO_IMG_SIZE,
    YOLO_CONF_THRESHOLD,
    YOLO_DEVICE,
    YOLO_USE_HALF,
    ROI_DOWNSCALE,
    MIN_COLOR_PIXELS,
    USE_CLAHE_FOR_ROI,
    MIN_BBOX_SIDE,
)


class YOLODetector:
    """
    YOLODetector initializes an Ultralytics YOLO model and performs detection.
    After object detection, for each bounding box we estimate the dominant (discrete)
    color label using HSV mask counting (fast).
    """

    def __init__(self,
                 color_definitions: Dict = COLOR_DEFINITIONS,
                 model_path: str = "yolov8n.pt",
                 conf_threshold: float = YOLO_CONF_THRESHOLD,
                 imgsz: int = YOLO_IMG_SIZE,
                 device: Optional[str] = YOLO_DEVICE,
                 use_half: bool = YOLO_USE_HALF,
                 roi_downscale: float = ROI_DOWNSCALE,
                 min_color_pixels: int = MIN_COLOR_PIXELS):
        self.color_definitions = color_definitions
        self.model_path = model_path
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.roi_downscale = float(roi_downscale)
        self.min_color_pixels = int(min_color_pixels)
        self.use_clahe = bool(USE_CLAHE_FOR_ROI)
        self.min_bbox_side = int(MIN_BBOX_SIDE)

        # Determine device
        if device is not None:
            self.device = device
        else:
            if torch is not None and torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"

        # only allow half precision on CUDA
        self.use_half = bool(use_half and self.device.startswith("cuda"))

        # Load model
        if YOLO is None:
            raise RuntimeError("Ultralytics YOLO package not installed. Install `pip install ultralytics`")

        if not os.path.exists(self.model_path):
            # allow model name recognized by ultralytics (it may auto-download)
            print(f"[YOLODetector] Model file not found at {self.model_path} (will attempt to let Ultralytics handle it).")

        # Instantiate model (Ultralytics handles remote name or file)
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            raise RuntimeError(f"[YOLODetector] Failed to load model '{self.model_path}': {e}")

        # Cache class names if available
        self.class_names = getattr(self.model, "names", {}) or {}
        print(f"[YOLODetector] Loaded model '{self.model_path}'. Device={self.device}, half={self.use_half}, imgsz={self.imgsz}")

        # Precompute reference HSV ranges arrays for speed (kept as lists of tuples)
        self._prepare_color_ranges()

    def _prepare_color_ranges(self):
        """
        Convert color ranges to numpy arrays for faster comparison.
        Stores `self.prepared_ranges` as dict: {color: [ (lower_np, upper_np), ... ]}
        """
        prepared = {}
        for cname, cinfo in self.color_definitions.items():
            ranges = []
            for r in cinfo.get("ranges", []):
                lower = np.array(r["lower"], dtype=np.uint8)
                upper = np.array(r["upper"], dtype=np.uint8)
                ranges.append((lower, upper))
            prepared[cname] = ranges
        self.prepared_ranges = prepared

    def _apply_clahe_to_roi(self, roi_bgr: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (on L channel of LAB) to ROI to reduce lighting bias.
        """
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _estimate_color_fast(self, roi_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Fast color estimation inside ROI:
         - downscale ROI (speed)
         - optional CLAHE
         - convert to HSV and count inRange pixels for each color range
         - return best color if matching pixels exceed threshold
        Returns dict or None:
            {"color": <name>, "count": <matched_pixels>, "dominant_bgr": (B,G,R)}
        """
        h_roi, w_roi = roi_bgr.shape[:2]
        if h_roi < self.min_bbox_side or w_roi < self.min_bbox_side:
            return None

        # downscale for speed
        if self.roi_downscale is not None and self.roi_downscale != 1.0:
            small = cv2.resize(roi_bgr, (0, 0), fx=self.roi_downscale, fy=self.roi_downscale, interpolation=cv2.INTER_AREA)
        else:
            small = roi_bgr

        if self.use_clahe:
            try:
                small = self._apply_clahe_to_roi(small)
            except Exception:
                # if CLAHE fails for any reason, continue without it
                pass

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        best_color = None
        best_count = 0
        counts = {}

        for cname, ranges in self.prepared_ranges.items():
            total = 0
            for (lower, upper) in ranges:
                mask = cv2.inRange(hsv, lower, upper)
                total += int(cv2.countNonZero(mask))
            counts[cname] = total
            if total > best_count:
                best_count = total
                best_color = cname

        if best_color is None or best_count < self.min_color_pixels:
            return None

        dominant_bgr = tuple(int(c) for c in self.color_definitions[best_color].get("bgr", (0, 255, 0)))
        return {"color": best_color, "count": int(best_count), "dominant_bgr": dominant_bgr, "counts": counts}

    def detect(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Run YOLO detection on BGR frame, then estimate discrete color inside each bbox.
        Returns annotated frame and stats dict.
        """
        stats: Dict[str, Any] = {
            "timestamp": datetime.datetime.now().isoformat(),
            "detections": [],
            "objects": {},
            "fps": 0.0,
            "frame_shape": frame_bgr.shape,
            "detection_count": 0
        }

        if frame_bgr is None or frame_bgr.size == 0:
            stats["error"] = "empty_frame"
            return frame_bgr, stats

        start = time.time()
        out = frame_bgr.copy()

        # convert to RGB for Ultralytics (Ultralytics usually accepts BGR but keep consistent)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Call model: pass device/half/imgsz for speed
        try:
            results = self.model(
                rgb,
                device=self.device,
                half=self.use_half,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                verbose=False
            )
        except Exception as e:
            # if inference fails, return original frame and error in stats
            stats["error"] = f"inference_error: {e}"
            return out, stats

        total_detected = 0

        # handle results (Ultralytics Results can be iterated; each result usually has .boxes)
        for result in results:
            # Boxes container may be result.boxes
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                # fallback: try result.pred or result.xyxy if API differs
                alt = getattr(result, "xyxy", None) or getattr(result, "pred", None)
                if alt is None:
                    continue
                # try to parse alt container
                try:
                    preds = alt[0].cpu().numpy() if hasattr(alt[0], "cpu") else np.array(alt[0])
                except Exception:
                    preds = []
                for det in preds:
                    # expected det: [x1,y1,x2,y2,conf,cls]
                    if len(det) < 6:
                        continue
                    x1, y1, x2, y2, conf, cls_id = det[:6]
                    try:
                        cls_id = int(cls_id)
                    except Exception:
                        cls_id = int(round(cls_id))
                    label = self.class_names.get(cls_id, f"class_{cls_id}")
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                    # check bbox size
                    if (x2 - x1) < self.min_bbox_side or (y2 - y1) < self.min_bbox_side:
                        continue

                    roi = frame_bgr[y1:y2, x1:x2]
                    color_info = self._estimate_color_fast(roi)

                    det_record = {
                        "class": label,
                        "confidence": float(conf),
                        "bbox": (x1, y1, x2, y2),
                        "dominant_color": color_info["color"] if color_info else None,
                        "color_count": color_info["count"] if color_info else 0
                    }
                    stats["detections"].append(det_record)
                    stats["objects"].setdefault(label, {"count": 0, "colors": {}})
                    stats["objects"][label]["count"] += 1
                    if color_info:
                        stats["objects"][label]["colors"].setdefault(color_info["color"], 0)
                        stats["objects"][label]["colors"][color_info["color"]] += 1

                    # Draw
                    draw_color = color_info["dominant_bgr"] if color_info else (0, 255, 0)
                    cv2.rectangle(out, (x1, y1), (x2, y2), draw_color, 2)
                    lbl = f"{label} {float(conf):.2f}"
                    if color_info:
                        lbl += f" ({color_info['color']})"
                    (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(out, (x1, y1 - 20), (x1 + tw, y1), draw_color, -1)
                    cv2.putText(out, lbl, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                    total_detected += 1
                continue  # processed alt preds

            # Standard path: iterate over box objects
            for box in boxes:
                # Each box has attributes xyxy, conf, cls (Ultralytics Box)
                try:
                    xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else np.array(box.xyxy[0])
                    conf = float(box.conf[0].cpu().numpy()) if hasattr(box.conf[0], "cpu") else float(box.conf[0])
                    cls_id = int(box.cls[0].cpu().numpy()) if hasattr(box.cls[0], "cpu") else int(box.cls[0])
                except Exception:
                    # fallback: try direct numpy conversion
                    try:
                        xyxy = np.array(box.xyxy[0])
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                    except Exception as e:
                        # cannot parse this box
                        continue

                if conf < self.conf_threshold:
                    continue

                x1, y1, x2, y2 = map(int, xyxy[:4])
                # clamp
                h_frame, w_frame = frame_bgr.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_frame - 1, x2), min(h_frame - 1, y2)
                if (x2 - x1) < self.min_bbox_side or (y2 - y1) < self.min_bbox_side:
                    continue

                label = self.class_names.get(cls_id, f"class_{cls_id}")

                roi = frame_bgr[y1:y2, x1:x2]
                color_info = self._estimate_color_fast(roi)

                det_record = {
                    "class": label,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                    "dominant_color": color_info["color"] if color_info else None,
                    "color_count": color_info["count"] if color_info else 0
                }
                stats["detections"].append(det_record)
                stats["objects"].setdefault(label, {"count": 0, "colors": {}})
                stats["objects"][label]["count"] += 1
                if color_info:
                    stats["objects"][label]["colors"].setdefault(color_info["color"], 0)
                    stats["objects"][label]["colors"][color_info["color"]] += 1

                draw_color = color_info["dominant_bgr"] if color_info else (0, 255, 0)
                cv2.rectangle(out, (x1, y1), (x2, y2), draw_color, 2)
                lbl = f"{label} {conf:.2f}"
                if color_info:
                    lbl += f" ({color_info['color']})"
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(out, (x1, y1 - 20), (x1 + tw, y1), draw_color, -1)
                cv2.putText(out, lbl, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                total_detected += 1

        elapsed = time.time() - start
        stats["fps"] = 1.0 / (elapsed + 1e-6)
        stats["detection_count"] = total_detected
        return out, stats
