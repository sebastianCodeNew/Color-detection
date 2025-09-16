#!/usr/bin/env python3
"""
YOLOv8 + Color Detection (single file, no flags)
- Jalankan langsung: python yolo_color_detection.py
- Membuka webcam, mendeteksi objek dengan YOLOv8
- Untuk setiap bounding box, deteksi warna dominan (Red, Yellow, Green, Blue)
"""

import cv2
import numpy as np
import time
from ultralytics import YOLO

# =====================
# Konfigurasi Warna
# =====================
COLOR_DEFINITIONS = {
    "RED": [
        {"lower": np.array([0, 120, 70]), "upper": np.array([10, 255, 255])},
        {"lower": np.array([170, 120, 70]), "upper": np.array([180, 255, 255])}
    ],
    "YELLOW": [
        {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])}
    ],
    "GREEN": [
        {"lower": np.array([35, 80, 40]), "upper": np.array([85, 255, 255])}
    ],
    "BLUE": [
        {"lower": np.array([90, 80, 2]), "upper": np.array([130, 255, 255])}
    ]
}

# Warna untuk drawing box
COLOR_BGR = {
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "GREEN": (0, 255, 0),
    "BLUE": (255, 0, 0)
}

# =====================
# Fungsi bantu
# =====================
def detect_dominant_color(roi):
    """Deteksi warna dominan dari ROI dengan HSV masking."""
    if roi is None or roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    color_areas = {}

    for color_name, ranges in COLOR_DEFINITIONS.items():
        mask_total = None
        for r in ranges:
            mask = cv2.inRange(hsv, r["lower"], r["upper"])
            mask_total = mask if mask_total is None else cv2.bitwise_or(mask_total, mask)

        area = cv2.countNonZero(mask_total)
        color_areas[color_name] = area

    # Ambil warna dengan area paling besar
    dominant_color = max(color_areas, key=color_areas.get)
    if color_areas[dominant_color] > 0:
        return dominant_color
    return None

# =====================
# Main
# =====================
def main():
    # Load YOLOv8 model (nano agar ringan)
    model = YOLO("yolov8n.pt")  # pastikan file sudah ada, atau otomatis diunduh

    # Buka webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: tidak bisa membuka webcam")
        return

    prev_time = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: tidak bisa membaca frame")
            break

        frame_count += 1
        start_detect = time.time()

        # Inference YOLO
        results = model(frame, verbose=False)

        # Salin frame untuk ditampilkan
        output_frame = frame.copy()

        # Proses setiap detection
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()  # x1,y1,x2,y2,conf,class
            confs = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for (box, conf, class_id) in zip(boxes, confs, class_ids):
                x1, y1, x2, y2 = map(int, box[:4])
                class_name = model.names[class_id]
                confidence = float(conf)

                # Crop ROI untuk deteksi warna
                roi = frame[y1:y2, x1:x2]
                dominant_color = detect_dominant_color(roi)

                # Tentukan warna box (default hijau)
                box_color = (0, 255, 0)
                if dominant_color in COLOR_BGR:
                    box_color = COLOR_BGR[dominant_color]

                # Gambar bounding box
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_color, 2)

                # Teks label
                label = f"{class_name} {confidence:.2f}"
                if dominant_color:
                    label += f" - {dominant_color}"

                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(output_frame, (x1, y1 - 20), (x1 + text_w, y1), box_color, -1)
                cv2.putText(output_frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # FPS
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time + 1e-6)
        prev_time = current_time
        cv2.putText(output_frame, f"FPS: {fps:.1f} | Frame: {frame_count}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("YOLOv8 Color Detection", output_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
