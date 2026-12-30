# CodeAlpha Object Detection and Tracking

Real-time object detection and tracking using a pretrained YOLO model, Ultralytics tracking, and OpenCV.

## Features
- Webcam or video-file input
- Pretrained YOLO object detector
- Bounding boxes and class labels
- ByteTrack tracking IDs across video frames
- Quit with Q or Esc

## Requirements
- Python 3.9 or newer
- A webcam for live input (optional if using a video file)
- Internet connection on first run to download the model weights
- A laptop capable of running the selected model

## Setup
Create and activate a virtual environment.

Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:
```bash
python -m venv .venv
source .venv/bin/activate
```

Install packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run with webcam
```bash
python main.py
```

## Run with a video file
```bash
python main.py --source path/to/video.mp4
```

Optional confidence threshold:
```bash
python main.py --conf 0.50
```

## How it works
1. OpenCV reads frames from the webcam or video.
2. YOLO predicts objects in each frame.
3. Ultralytics tracking with ByteTrack associates detections between frames.
4. OpenCV displays the annotated frame with labels, boxes, and tracking IDs.

## Notes and limitations
- The first run may take time because model weights are downloaded.
- Performance depends on laptop hardware; use the small `yolo11n.pt` model for a lighter workload.
- Webcam access may be blocked by operating-system privacy settings or another application.
- This project is for learning and demonstration. Avoid using it to identify or monitor people.

## Internship task
CodeAlpha AI Internship — Task 4: Object Detection and Tracking.
