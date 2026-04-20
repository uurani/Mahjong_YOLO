from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO segmentation labels to detection bbox labels in-place."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset"),
        help="Dataset root containing train/valid/test and labels folders.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        help="Splits to process.",
    )
    parser.add_argument(
        "--backup-suffix",
        type=str,
        default=".segbak",
        help="Backup suffix for original labels; empty string disables backup.",
    )
    return parser.parse_args()


def convert_line(line: str) -> str | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    # Already detection format: cls x y w h
    if len(parts) == 5:
        return " ".join(parts)

    try:
        cls_id = int(parts[0])
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(coords) < 4 or len(coords) % 2 != 0:
        return None

    xs = coords[0::2]
    ys = coords[1::2]
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    xc = (x_min + x_max) / 2.0
    yc = (y_min + y_max) / 2.0
    w = x_max - x_min
    h = y_max - y_min
    if w <= 0 or h <= 0:
        return None

    return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def process_file(path: Path, backup_suffix: str) -> tuple[int, int, int]:
    raw = path.read_text(encoding="utf-8").splitlines()
    converted_lines: list[str] = []
    converted_count = 0
    invalid_count = 0

    for line in raw:
        if line.strip() == "":
            continue
        new_line = convert_line(line)
        if new_line is None:
            invalid_count += 1
            continue
        if len(line.strip().split()) > 5:
            converted_count += 1
        converted_lines.append(new_line)

    if backup_suffix:
        backup = path.with_suffix(path.suffix + backup_suffix)
        if not backup.exists():
            backup.write_text("\n".join(raw) + ("\n" if raw else ""), encoding="utf-8")

    path.write_text("\n".join(converted_lines) + ("\n" if converted_lines else ""), encoding="utf-8")
    return len(raw), converted_count, invalid_count


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset_root not found: {dataset_root}")

    total_files = 0
    total_lines = 0
    total_converted = 0
    total_invalid = 0

    for split in args.splits:
        label_dir = dataset_root / split / "labels"
        if not label_dir.exists():
            print(f"[skip] split={split}, label_dir not found: {label_dir}")
            continue

        split_files = sorted(label_dir.rglob("*.txt"))
        split_converted = 0
        split_invalid = 0
        for f in split_files:
            lines, converted, invalid = process_file(f, args.backup_suffix)
            total_files += 1
            total_lines += lines
            total_converted += converted
            total_invalid += invalid
            split_converted += converted
            split_invalid += invalid
        print(f"[{split}] files={len(split_files)} converted_lines={split_converted} invalid_lines_dropped={split_invalid}")

    print(
        f"[summary] files={total_files} lines={total_lines} "
        f"converted_lines={total_converted} invalid_lines_dropped={total_invalid}"
    )


if __name__ == "__main__":
    main()
