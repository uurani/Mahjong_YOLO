from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-image ONNX OCR inference for Mahjong tiles.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to ONNX model")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.55, help="IoU threshold")
    parser.add_argument("--device", type=str, default="0", help="Inference device, e.g. 0/cpu")
    parser.add_argument("--max-det", type=int, default=20, help="Max detections")
    return parser.parse_args()


def map_name_to_tile_id(name: str) -> str | None:
    s = name.strip()
    if not s:
        return None

    lower = s.lower()
    # 34-class naming
    if re.match(r"^[1-9][mps]$", lower):
        return f"{lower[1]}{lower[0]}"
    if lower in {"east", "south", "west", "north", "red", "green", "white"}:
        honor = {
            "east": "z1",
            "south": "z2",
            "west": "z3",
            "north": "z4",
            "red": "z5",
            "green": "z6",
            "white": "z7",
        }
        return honor[lower]

    # 42-class roboflow naming, e.g. 1B/2C/9D/EW/RD/WW
    upper = s.upper()
    m = re.match(r"^([1-9])([BCD])$", upper)
    if m:
        num = m.group(1)
        suit = m.group(2)
        # Roboflow 42 类命名：B=条(索), C=万, D=筒
        suit_map = {"B": "s", "C": "m", "D": "p"}
        return f"{suit_map[suit]}{num}"

    honors = {
        "EW": "z1",
        "SW": "z2",
        "WW": "z3",
        "NW": "z4",
        "RD": "z5",
        "GD": "z6",
        "WD": "z7",
    }
    return honors.get(upper)


def main() -> None:
    args = parse_args()
    if not args.onnx.exists():
        raise FileNotFoundError(f"onnx not found: {args.onnx}")
    if not args.image.exists():
        raise FileNotFoundError(f"image not found: {args.image}")

    model = YOLO(str(args.onnx))
    results = model.predict(
        source=str(args.image),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        max_det=args.max_det,
        save=False,
        verbose=False,
    )
    if not results:
        print(json.dumps({"tile_ids": [], "confidence": 0.0, "low_confidence": True, "unsupported_count": 0}))
        return

    r = results[0]
    boxes = r.boxes
    names = r.names
    if boxes is None or len(boxes) == 0:
        print(json.dumps({"tile_ids": [], "confidence": 0.0, "low_confidence": True, "unsupported_count": 0}))
        return

    items = []
    for b in boxes:
        cls_id = int(b.cls.item())
        conf = float(b.conf.item())
        xyxy = b.xyxy[0].tolist()
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        name = str(names.get(cls_id, str(cls_id)))
        tile_id = map_name_to_tile_id(name)
        items.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "conf": conf,
            "name": name,
            "tile_id": tile_id,
        })

    # sort roughly top-to-bottom then left-to-right
    items.sort(key=lambda x: (round(x["y1"] / 24), x["x1"]))
    supported = [it for it in items if it["tile_id"] is not None]
    unsupported = len(items) - len(supported)
    tile_ids = [str(it["tile_id"]) for it in supported]
    avg_conf = sum(it["conf"] for it in supported) / len(supported) if supported else 0.0

    out = {
        "tile_ids": tile_ids,
        "confidence": avg_conf,
        "low_confidence": avg_conf < 0.75,
        "unsupported_count": unsupported,
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
