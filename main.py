import argparse
import cv2
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time object detection and tracking using YOLO and OpenCV."
    )
    parser.add_argument("--source", default="0",
                        help="Webcam index (0) or path to a video file.")
    parser.add_argument("--model", default="yolo11n.pt",
                        help="Ultralytics model file. It downloads automatically if needed.")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold from 0 to 1.")
    return parser.parse_args()

def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    print("Loading model...")
    model = YOLO(args.model)
    print("Starting video. Press Q or ESC to quit.")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video source. Check webcam permissions or the video file path."
        )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Video ended or a frame could not be read.")
                break

            # persist=True keeps track IDs consistent between consecutive frames.
            results = model.track(
                frame, persist=True, conf=args.conf, tracker="bytetrack.yaml",
                verbose=False
            )
            annotated = results[0].plot()
            cv2.imshow("CodeAlpha - Object Detection and Tracking", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
