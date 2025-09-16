import cv2
from ultralytics import YOLO
import numpy as np

# definisi warna (HSV range)
COLOR_DEFINITIONS = {
    "RED": [
        {"lower": np.array([0, 120, 70]), "upper": np.array([10, 255, 255])},
        {"lower": np.array([170, 120, 70]), "upper": np.array([180, 255, 255])},
    ],
    "YELLOW": [
        {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])}
    ],
    "GREEN": [
        {"lower": np.array([35, 80, 40]), "upper": np.array([85, 255, 255])}
    ],
    "BLUE": [
        {"lower": np.array([90, 80, 2]), "upper": np.array([130, 255, 255])}
    ],
}

# === SETUP SOURCE ===
# Kalau pakai HP (IP Webcam)
# buka app "IP Webcam" → ambil URL, misalnya: http://192.168.1.5:8080/video
SOURCE = "http://192.168.100.17:8080/video"   # ganti sesuai IP HP kamu
# Kalau mau kembali ke webcam laptop → SOURCE = 0

# load YOLO
model = YOLO("yolov8n.pt")

def detect_colors(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    color_areas = {}
    for cname, ranges in COLOR_DEFINITIONS.items():
        mask_total = None
        for r in ranges:
            mask = cv2.inRange(hsv, r["lower"], r["upper"])
            mask_total = mask if mask_total is None else cv2.bitwise_or(mask_total, mask)
        area = cv2.countNonZero(mask_total)
        if area > 0:
            color_areas[cname] = area
    if color_areas:
        return max(color_areas, key=color_areas.get)
    return None

cap = cv2.VideoCapture(SOURCE)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            roi = frame[y1:y2, x1:x2]
            dominant_color = detect_colors(roi) if roi.size > 0 else None

            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            text = f"{label} {conf:.2f}"
            if dominant_color:
                text += f" ({dominant_color})"

            cv2.putText(frame, text, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("YOLO MobileCam Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
