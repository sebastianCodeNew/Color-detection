"""
main.py - Unified Color & Object Detection with Classic and YOLO modes.

Features:
- Real-time FPS, timestamp, color summary overlay.
- CSV & JSON logging.
- Screenshot & video saving.
- Modular and extendable.
"""

import cv2
import os
import time
import datetime
import argparse
import json
import csv

from detectors.classic_detector import ClassicColorDetector
from detectors.yolo_detector import YOLODetector
from utils.config import (
    COLOR_DEFINITIONS,
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA,
    OUTPUT_DIR,
    SCREENSHOT_DIR,
    VIDEO_DIR,
    CSV_LOG_DIR,
    JSON_LOG_DIR,
    LOG_EVERY_N_FRAMES,
)


# ---------------- UTILS ----------------
def ensure_directories():
    """Ensure all output directories exist."""
    for d in [OUTPUT_DIR, SCREENSHOT_DIR, VIDEO_DIR, CSV_LOG_DIR, JSON_LOG_DIR]:
        os.makedirs(d, exist_ok=True)


def save_json_log(stats, frame_count):
    """Save per-frame detection stats to JSON file."""
    filename = os.path.join(JSON_LOG_DIR, f"frame_{frame_count:06d}.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def save_csv_log(stats, csv_writer, frame_count):
    """Append detection stats to CSV log."""
    for det in stats.get("detections", []):
        csv_writer.writerow([
            frame_count,
            stats.get("timestamp", ""),
            det.get("color", ""),
            det.get("shape", ""),
            det.get("area", 0),
            det.get("center", (0, 0)),
            det.get("bounding_box", (0, 0, 0, 0)),
            stats.get("fps", 0),
        ])


def draw_overlay(frame, stats):
    """Overlay FPS, timestamp, and color summary on the frame."""
    fps = stats.get("fps", 0)
    timestamp = stats.get("timestamp", "")
    colors = stats.get("colors", {})

    # Header
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"Time: {timestamp}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Color summary
    y_offset = 85
    total_objects = 0
    for cname, summary in colors.items():
        line = f"{cname}: {summary['count']} obj"
        cv2.putText(frame, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_offset += 25
        total_objects += summary["count"]

    # Total
    cv2.putText(frame, f"TOTAL OBJECTS: {total_objects}", (10, y_offset + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    return frame


# ---------------- MAIN ----------------
def main():
    parser = argparse.ArgumentParser(description="Color & Object Detection")
    parser.add_argument("--source", type=str, default="0",
                        help="Video source (0 for webcam, or path to video file)")
    parser.add_argument("--detector", type=str, default="classic",
                        choices=["classic", "yolo"],
                        help="Choose detector type")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="YOLO model path (only used if detector=yolo)")
    parser.add_argument("--save_video", action="store_true",
                        help="Save output video")
    parser.add_argument("--save_logs", action="store_true",
                        help="Save logs to CSV and JSON")
    args = parser.parse_args()

    ensure_directories()

    # Initialize detector
    if args.detector == "classic":
        detector = ClassicColorDetector(
            color_definitions=COLOR_DEFINITIONS,
            min_contour_area=MIN_CONTOUR_AREA,
            max_contour_area=MAX_CONTOUR_AREA,
        )
    else:
        detector = YOLODetector(
            color_definitions=COLOR_DEFINITIONS,
            model_path=args.model,
            conf_threshold=0.5,
        )

    # Open video source
    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video source {args.source}")
        return

    # Video writer
    video_writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = os.path.join(VIDEO_DIR, f"output_{timestamp}.mp4")
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
        print(f"🎥 Saving video to {video_path}")

    # CSV logging
    csv_file, csv_writer = None, None
    if args.save_logs:
        csv_path = os.path.join(CSV_LOG_DIR, "detections.csv")
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame", "timestamp", "color", "shape",
            "area", "center", "bounding_box", "fps"
        ])
        print(f"📝 Saving logs to {csv_path}")

    frame_count = 0
    screenshot_count = 0
    print("✅ Detection started. Press 'q' to quit, 's' to save screenshot.")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ End of video stream or cannot fetch frame.")
            break

        frame_count += 1
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        # Run detection
        output_frame, stats = detector.detect(frame)
        stats["fps"] = fps
        stats["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Save logs
        if args.save_logs and frame_count % LOG_EVERY_N_FRAMES == 0:
            save_json_log(stats, frame_count)
            save_csv_log(stats, csv_writer, frame_count)

        # Draw overlay
        output_frame = draw_overlay(output_frame, stats)

        # Write video
        if video_writer is not None:
            video_writer.write(output_frame)

        # Show
        cv2.imshow("Detection", output_frame)

        # Key control
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("👋 Quitting...")
            break
        elif key == ord("s"):
            screenshot_count += 1
            fname = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            path = os.path.join(SCREENSHOT_DIR, fname)
            cv2.imwrite(path, output_frame)
            print(f"📸 Screenshot saved: {path}")

    # Cleanup
    cap.release()
    if video_writer is not None:
        video_writer.release()
    if csv_file is not None:
        csv_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
