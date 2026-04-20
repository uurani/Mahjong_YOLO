from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [onnx-check] {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick ONNX inference check.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to best.onnx")
    parser.add_argument("--source", type=Path, required=True, help="Test image path or folder")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.55, help="IoU threshold")
    parser.add_argument("--device", type=str, default="0", help="Inference device, e.g. 0/cpu")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("artifacts/onnx_check"),
        help="Directory to save visualized results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    log(
        "start with "
        f"onnx={args.onnx}, source={args.source}, imgsz={args.imgsz}, "
        f"conf={args.conf}, iou={args.iou}, device={args.device}, save_dir={args.save_dir}"
    )

    model = YOLO(str(args.onnx))
    results = model.predict(
        source=str(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        project=str(args.save_dir),
        name="pred",
    )

    total = 0
    for idx, result in enumerate(results, start=1):
        count = len(result.boxes)
        total += count
        image_name = Path(result.path).name if result.path else f"image_{idx}"
        log(f"image={image_name}, detections={count}")

    pred_dir = args.save_dir / "pred"
    log(f"done. total_detections={total}")
    log(f"visualized_output_dir={pred_dir}")


if __name__ == "__main__":
    main()
