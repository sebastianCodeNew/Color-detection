"""
classic_detector.py

Classic color-based detector using OpenCV HSV masks + contours.
Returns annotated frame and a stats dictionary with detections and per-color summaries.
"""

import cv2
import numpy as np
import time
import datetime
from typing import Dict, Any, Tuple
from collections import defaultdict
from utils.config import (
    COLOR_DEFINITIONS,
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA,
    EPSILON_FACTOR,
    KERNEL_ERODE,
    KERNEL_DILATE,
)

class ClassicColorDetector:
    """
    Classic color detector using HSV thresholding, morphological cleanup,
    contour extraction, and simple polygonal shape classification.
    """

    def __init__(self,
                 color_definitions: Dict = COLOR_DEFINITIONS,
                 min_contour_area: int = MIN_CONTOUR_AREA,
                 max_contour_area: int = MAX_CONTOUR_AREA):
        self.color_definitions = color_definitions
        self.min_contour_area = int(min_contour_area)
        self.max_contour_area = int(max_contour_area)
        self.kernel_erode = KERNEL_ERODE.copy()
        self.kernel_dilate = KERNEL_DILATE.copy()

    def _apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        """
        Clean binary mask: erode then dilate (opening-like).
        Returns processed mask.
        """
        if mask is None or mask.size == 0:
            return mask
        mask = cv2.erode(mask, self.kernel_erode, iterations=1)
        mask = cv2.dilate(mask, self.kernel_dilate, iterations=2)
        return mask

    def _get_contour_shape(self, contour: np.ndarray) -> Tuple[str, np.ndarray]:
        """
        Approximate contour and infer basic shape name.
        Returns (shape_name, approx_contour).
        """
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            return "Unknown", contour
        epsilon = EPSILON_FACTOR * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        num = len(approx)

        if num == 3:
            return "Triangle", approx
        if num == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect = float(w) / h if h != 0 else 0
            return ("Square" if 0.95 <= aspect <= 1.05 else "Rectangle"), approx
        if num == 5:
            return "Pentagon", approx
        if 6 <= num <= 8:
            return "Polygon", approx

        # fallback: circularity
        area = cv2.contourArea(contour)
        if area > 0:
            circ = 4 * np.pi * area / (perimeter * perimeter)
            if circ > 0.7:
                return "Circle", approx
        return "Unknown", approx

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Detect colored objects in the BGR frame.

        Returns:
            - output_frame: annotated frame (BGR)
            - stats: dict with keys:
                'timestamp','detections' (list), 'colors' (per-color summary), 'fps', 'frame_w','frame_h'
        """
        stats: Dict[str, Any] = {
            "timestamp": datetime.datetime.now().isoformat(),
            "detections": [],
            "colors": {},
            "fps": 0.0,
            "frame_w": frame.shape[1],
            "frame_h": frame.shape[0],
        }

        start = time.time()
        out = frame.copy()

        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        except Exception as e:
            # If conversion fails, return empty results
            stats["error"] = f"HSV conversion failed: {e}"
            return out, stats

        # For each color, create combined mask and find contours
        for cname, cinfo in self.color_definitions.items():
            combined_mask = None
            for r in cinfo.get("ranges", []):
                lower = np.array(r["lower"], dtype=np.uint8)
                upper = np.array(r["upper"], dtype=np.uint8)
                mask = cv2.inRange(hsv, lower, upper)
                mask = self._apply_morphology(mask)
                combined_mask = mask if combined_mask is None else cv2.bitwise_or(combined_mask, mask)

            if combined_mask is None or cv2.countNonZero(combined_mask) == 0:
                continue

            # find contours
            contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color_summary = {"count": 0, "total_area": 0, "shapes": defaultdict(int)}
            color_bgr = tuple(int(v) for v in cinfo.get("bgr", (0, 255, 0)))

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area <= 0:
                    continue
                if not (self.min_contour_area <= area <= self.max_contour_area):
                    # skip very small / very large contours
                    continue

                shape_name, approx = self._get_contour_shape(cnt)
                x, y, w, h = cv2.boundingRect(cnt)
                M = cv2.moments(cnt)
                if M.get("m00", 0) != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx, cy = (x + w // 2, y + h // 2)

                detection = {
                    "color": cname,
                    "shape": shape_name,
                    "area": int(area),
                    "center": (cx, cy),
                    "bbox": (int(x), int(y), int(w), int(h)),
                }
                stats["detections"].append(detection)

                # update per-color summary
                color_summary["count"] += 1
                color_summary["total_area"] += int(area)
                color_summary["shapes"][shape_name] += 1

                # draw results
                cv2.drawContours(out, [approx], -1, color_bgr, 2)
                cv2.rectangle(out, (x, y), (x + w, y + h), color_bgr, 2)
                label = f"{cname} {shape_name} {int(area)}"
                cv2.putText(out, label, (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 1, cv2.LINE_AA)

            if color_summary["count"] > 0:
                stats["colors"][cname] = color_summary

        elapsed = time.time() - start
        stats["fps"] = 1.0 / (elapsed + 1e-6)
        return out, stats
