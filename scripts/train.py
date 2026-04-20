from __future__ import annotations

import argparse
import platform
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [train] {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Mahjong tile detector with YOLOv8.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/data.yaml"),
        help="Path to dataset yaml (Roboflow default: dataset/data.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base model, e.g. yolov8n.pt / yolov8s.pt.",
    )
    parser.add_argument("--imgsz", type=int, default=960, help="Input image size.")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device, e.g. 0.")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers.")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "detect",
        help="Project output path (default: Mahjong_YOLO/runs/detect).",
    )
    parser.add_argument("--name", type=str, default="mahjong_34cls", help="Run name.")
    parser.add_argument("--patience", type=int, default=30, help="Early stop patience.")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic in last N epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if platform.system().lower() == "windows" and args.workers > 4:
        log(f"workers={args.workers} is high for Windows, fallback to workers=4")
        args.workers = 4
    if not args.data.exists():
        fallback = Path("dataset/dataset.yaml")
        if fallback.exists():
            log(f"data yaml not found: {args.data}, fallback to {fallback}")
            args.data = fallback
        else:
            raise FileNotFoundError(f"data yaml not found: {args.data}")
    log(
        "start with "
        f"data={args.data}, model={args.model}, imgsz={args.imgsz}, "
        f"epochs={args.epochs}, batch={args.batch}, device={args.device}, "
        f"workers={args.workers}, project={args.project}, name={args.name}"
    )
    model = YOLO(args.model)
    try:
        results = model.train(
            data=str(args.data),
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(args.project),
            name=args.name,
            patience=args.patience,
            close_mosaic=args.close_mosaic,
            cache=False,
            pretrained=True,
        )
    except RuntimeError as e:
        msg = str(e)
        if "MemoryError" in msg or "ArrayMemoryError" in msg or "DataLoader worker process" in msg:
            log(
                "dataloader memory error detected. Try lower settings: "
                "--batch 4 --workers 0 --imgsz 640 (or close other memory-heavy apps)."
            )
        raise
    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    if save_dir is not None:
        save_dir = Path(save_dir)
        log(f"training finished. run_dir={save_dir}")
        log(f"best_pt={save_dir / 'weights' / 'best.pt'}")
        log(f"last_pt={save_dir / 'weights' / 'last.pt'}")
        log(f"results_csv={save_dir / 'results.csv'}")
        log(f"curve_png={save_dir / 'results.png'}")
        log(f"val_confusion_matrix={save_dir / 'confusion_matrix.png'}")
    else:
        log("training finished, but save_dir not found from trainer object.")
    log(f"raw_result_type={type(results).__name__}")


if __name__ == "__main__":
    main()
