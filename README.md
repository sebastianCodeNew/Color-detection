# Advanced Real-Time Color and Object Detection with YOLOv8

## Project Description

This project provides a powerful and flexible solution for real-time object and color detection. It integrates the state-of-the-art **YOLOv8** object detector with robust color recognition algorithms. The application is designed to be modular, allowing users to switch between a traditional **Classic (HSV-based)** detector and the more advanced **YOLO-based** detector.

Key features include real-time video processing, screenshot and video recording capabilities, and detailed logging of detection data in both CSV and JSON formats.

---

## Installation Procedure

### Prerequisites

- Python 3.8 or newer
- `pip` and `venv` for package management
- A webcam or video file for input
- (Optional) An NVIDIA GPU with CUDA support for significantly better performance in YOLO mode.

### Setup Steps

1. **Clone the Repository**

   ```bash
   git clone https://github.com/sebastianCodeNew/Color-detection
   cd Color-detection
   ```
2. **Create and Activate a Virtual Environment**
   It is highly recommended to use a virtual environment to avoid conflicts with other Python projects.

   - **Windows**:

     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **macOS / Linux**:

     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. **Install Dependencies**
   All required packages are listed in the `requirements.txt` file. Install them with a single command:

   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

The application can be started from the command line with various options to customize its behavior.

### Basic Usage

- **Run with the Classic Detector**:

  ```bash
  python main.py --detector classic
  ```
- **Run with the YOLO Detector** (default):

  ```bash
  python main.py --detector yolo
  ```

### Command-Line Arguments

- `--source`: Specify the video source. Default is `0` for the primary webcam. You can also provide a path to a video file (e.g., `videos/my_video.mp4`).
- `--detector`: Choose the detection mode. Options are `classic` or `yolo`.
- `--model`: Path to the YOLO model file (e.g., `yolov8n.pt`). Only used with the `yolo` detector.
- `--save_video`: Add this flag to save the output with detection overlays as a video file in the `videos/` directory.
- `--save_logs`: Add this flag to enable logging of detection data to CSV and JSON files in the `logs/` directory.

### In-App Controls

- Press **`q`** to quit the application.
- Press **`s`** to save a screenshot to the `screenshots/` directory.

---

## How the Code Works

The project is structured to be modular and easy to understand.

1. **`main.py`**: This is the entry point of the application. It handles:

   - Parsing command-line arguments.
   - Initializing the video capture and the selected detector.
   - Running the main loop to process video frames.
   - Handling user input for quitting and saving screenshots.
   - Managing logging and video recording.
2. **`detectors/` Directory**: Contains the logic for the different detection modes.

   - `classic_detector.py`: Implements color detection using HSV color space filtering and contour analysis.
   - `yolo_detector.py`: Uses the YOLOv8 model to detect objects and then analyzes the color within the detected bounding boxes.
3. **`utils/config.py`**: A centralized configuration file where you can adjust:

   - `COLOR_DEFINITIONS`: The HSV ranges for the colors to be detected.
   - Contour area thresholds and other parameters.
   - Directory paths for outputs.

### The Detection Process

- **Classic Mode**: The frame is converted to the HSV color space. A mask is created for each defined color, and contours are found. These contours are then filtered by size to identify objects.
- **YOLO Mode**: The frame is passed to the YOLOv8 model, which returns a list of detected objects with their bounding boxes and class labels. For each bounding box, a color analysis is performed on the region of interest (ROI) to determine the dominant color.

---

## Screenshot/GIF

![Demo Screenshot](hsv.png)

![Demo Screenshot](docs/demo.png)
