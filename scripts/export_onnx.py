from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [export] {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX.")
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to best.pt",
    )
    parser.add_argument("--imgsz", type=int, default=960, help="Export image size.")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version.")
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export fp16 ONNX. Requires compatible GPU runtime.",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic shape export.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts"),
        help="Artifact output folder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log(
        "start with "
        f"weights={args.weights}, imgsz={args.imgsz}, opset={args.opset}, "
        f"half={args.half}, dynamic={args.dynamic}, out_dir={args.out_dir}"
    )

    model = YOLO(str(args.weights))
    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        half=args.half,
        dynamic=args.dynamic,
        simplify=True,
    )

    exported_path = Path(exported_path)
    target_path = args.out_dir / "best.onnx"
    if exported_path.resolve() != target_path.resolve():
        target_path.write_bytes(exported_path.read_bytes())

    log(f"exported_tmp_path={exported_path}")
    log(f"onnx_output={target_path}")
    log(f"onnx_size_bytes={target_path.stat().st_size}")


if __name__ == "__main__":
    main()
