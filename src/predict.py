import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.config import RUNS_DIR, DEFAULT_MODEL_NAME, DEFAULT_CONF, DEFAULT_DEVICE, LOG_LEVEL
from src.utils.io import setup_logger, ensure_dir


def is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}


def run_image(logger, model: YOLO, input_path: Path, out_path: Path, conf: float, show: bool):
    results = model.predict(source=str(input_path), conf=conf, verbose=False)
    results[0].save(filename=str(out_path))
    logger.info(f"Saved: {out_path.resolve()}")

    if show:
        img = cv2.imread(str(out_path))
        cv2.imshow("Prediction", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(logger, model: YOLO, input_path: Path, out_path: Path, conf: float, show: bool):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # If output is not .mp4, still write mp4v (works for most cases)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(source=frame, conf=conf, verbose=False)
        annotated = results[0].plot()
        writer.write(annotated)

        if show:
            cv2.imshow("Prediction (press q)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    logger.info(f"Saved: {out_path.resolve()}")


def main():
    logger = setup_logger(level=LOG_LEVEL)

    parser = argparse.ArgumentParser(description="YOLOv8 object detection on images/videos")
    parser.add_argument("--source", required=True, help="Path to an image or video")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="YOLO model name or path")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="cpu or cuda (if available)")
    parser.add_argument("--out", default=None, help="Output filename inside runs/ (optional)")
    parser.add_argument("--show", action="store_true", help="Show result window")
    args = parser.parse_args()

    src = Path(args.source)
    logger.info(f"Source: {src.resolve()}")
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    ensure_dir(RUNS_DIR)

    model = YOLO(args.model)
    model.to(args.device)

    # Output file naming
    if args.out:
        out_path = RUNS_DIR / args.out
    else:
        out_name = f"{src.stem}_pred{src.suffix if is_video(src) else '.jpg'}"
        out_path = RUNS_DIR / out_name

    if is_video(src):
        run_video(logger, model, src, out_path, args.conf, args.show)
    else:
        run_image(logger, model, src, out_path, args.conf, args.show)


if __name__ == "__main__":
    main()