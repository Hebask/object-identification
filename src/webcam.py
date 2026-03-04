import argparse
import time
import cv2
from ultralytics import YOLO

from src.config import RUNS_DIR, DEFAULT_MODEL_NAME, DEFAULT_CONF, DEFAULT_DEVICE, LOG_LEVEL
from src.utils.io import setup_logger, ensure_dir


def main():
    logger = setup_logger(level=LOG_LEVEL)

    parser = argparse.ArgumentParser(description="YOLOv8 webcam object detection")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (0 default)")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="YOLO model name or path")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="cpu or cuda (if available)")
    parser.add_argument("--save", action="store_true", help="Save output video to runs/")
    args = parser.parse_args()

    ensure_dir(RUNS_DIR)

    model = YOLO(args.model)
    model.to(args.device)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try --camera 1 or check permissions.")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_cam = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = None
    if args.save:
        out_path = RUNS_DIR / "webcam_pred.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_cam, (w, h))
        logger.info(f"Saving to: {out_path.resolve()}")

    logger.info("Press 'q' to quit.")
    last = time.time()
    frame_count = 0
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(source=frame, conf=args.conf, verbose=False)
        annotated = results[0].plot()

        frame_count += 1
        now = time.time()
        if now - last >= 1.0:
            fps = frame_count / (now - last)
            frame_count = 0
            last = now

        # FPS overlay (green)
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        if writer:
            writer.write(annotated)

        cv2.imshow("Webcam Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()