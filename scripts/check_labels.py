from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check YOLO dataset labels quality for train/val/test."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/data.yaml"),
        help="Path to dataset yaml (supports Roboflow data.yaml).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional dataset root override. Normally inferred from --data.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=34,
        help="Number of classes, valid class_id range is [0, num_classes-1].",
    )
    parser.add_argument(
        "--show-bad-samples",
        type=int,
        default=10,
        help="Max bad sample lines to show.",
    )
    return parser.parse_args()


def parse_yolo_line(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        cls_id = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
    except ValueError:
        return None
    return cls_id, x, y, w, h


def check_split(
    split_name: str,
    image_dir: Path,
    num_classes: int,
    bad_samples_limit: int,
) -> dict[str, object]:
    # Prefer Roboflow layout: <split>/images and <split>/labels
    if image_dir.name == "images":
        labels_dir = image_dir.parent / "labels"
    else:
        # Fallback for older layout: dataset/images/<split> -> dataset/labels/<split>
        labels_dir = image_dir.parent.parent / "labels" / image_dir.parent.name

    images = sorted([p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]) if image_dir.exists() else []

    total_images = len(images)
    missing_label_files = 0
    empty_label_files = 0
    non_empty_label_files = 0
    total_boxes = 0
    invalid_lines = 0
    class_counter: Counter[int] = Counter()
    bad_samples: list[str] = []

    for img in images:
        rel = img.relative_to(image_dir)
        label = labels_dir / rel.with_suffix(".txt")
        if not label.exists():
            missing_label_files += 1
            if len(bad_samples) < bad_samples_limit:
                bad_samples.append(f"missing label: {label}")
            continue

        raw = label.read_text(encoding="utf-8").strip()
        if raw == "":
            empty_label_files += 1
            continue

        non_empty_label_files += 1
        for line_no, line in enumerate(raw.splitlines(), start=1):
            parsed = parse_yolo_line(line)
            if parsed is None:
                invalid_lines += 1
                if len(bad_samples) < bad_samples_limit:
                    bad_samples.append(f"format error: {label}:{line_no} -> {line}")
                continue
            cls_id, x, y, w, h = parsed
            if not (0 <= cls_id < num_classes):
                invalid_lines += 1
                if len(bad_samples) < bad_samples_limit:
                    bad_samples.append(f"class id out of range: {label}:{line_no} -> {cls_id}")
                continue
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0 and w > 0 and h > 0):
                invalid_lines += 1
                if len(bad_samples) < bad_samples_limit:
                    bad_samples.append(f"bbox out of range: {label}:{line_no} -> {line}")
                continue
            total_boxes += 1
            class_counter[cls_id] += 1

    return {
        "split": split_name,
        "total_images": total_images,
        "missing_label_files": missing_label_files,
        "empty_label_files": empty_label_files,
        "non_empty_label_files": non_empty_label_files,
        "total_boxes": total_boxes,
        "invalid_lines": invalid_lines,
        "class_counter": class_counter,
        "bad_samples": bad_samples,
    }


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        fallback = Path("dataset/dataset.yaml").resolve()
        if fallback.exists():
            data_yaml = fallback
        else:
            raise FileNotFoundError(f"dataset yaml not found: {args.data}")

    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    dataset_root = args.dataset_root.resolve() if args.dataset_root is not None else data_yaml.parent.resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset_root not found: {dataset_root}")

    split_keys = [k for k in ("train", "val", "test") if data.get(k)]
    if not split_keys:
        raise ValueError(f"no train/val/test fields in dataset yaml: {data_yaml}")

    split_map: dict[str, Path] = {}
    for key in split_keys:
        raw = str(data[key])
        p = Path(raw)
        if not p.is_absolute():
            p = (data_yaml.parent / p).resolve()
        if not p.exists() and raw.startswith("../"):
            # Some Roboflow zips use ../train/images style, but users may place
            # the extracted folders under dataset/train|valid|test.
            normalized = raw
            while normalized.startswith("../"):
                normalized = normalized[3:]
            alt = (data_yaml.parent / normalized).resolve()
            if alt.exists():
                p = alt
        split_map[key] = p

    print(f"dataset_root={dataset_root}")
    print(f"data_yaml={data_yaml}")
    print(f"num_classes={args.num_classes}")
    print("")

    total_class_counter: Counter[int] = Counter()
    grand = {
        "images": 0,
        "missing": 0,
        "empty": 0,
        "non_empty": 0,
        "boxes": 0,
        "invalid": 0,
    }

    all_bad_samples: list[str] = []

    for split_name, image_dir in split_map.items():
        r = check_split(split_name, image_dir, args.num_classes, args.show_bad_samples)
        print(f"[{split_name}]")
        print(f"- images_dir: {image_dir}")
        print(f"- images: {r['total_images']}")
        print(f"- missing_label_files: {r['missing_label_files']}")
        print(f"- empty_label_files: {r['empty_label_files']}")
        print(f"- non_empty_label_files: {r['non_empty_label_files']}")
        print(f"- total_boxes: {r['total_boxes']}")
        print(f"- invalid_lines: {r['invalid_lines']}")
        print("")

        grand["images"] += int(r["total_images"])
        grand["missing"] += int(r["missing_label_files"])
        grand["empty"] += int(r["empty_label_files"])
        grand["non_empty"] += int(r["non_empty_label_files"])
        grand["boxes"] += int(r["total_boxes"])
        grand["invalid"] += int(r["invalid_lines"])
        total_class_counter.update(r["class_counter"])  # type: ignore[arg-type]
        all_bad_samples.extend(r["bad_samples"])  # type: ignore[arg-type]

    print("[summary]")
    print(f"- images: {grand['images']}")
    print(f"- missing_label_files: {grand['missing']}")
    print(f"- empty_label_files: {grand['empty']}")
    print(f"- non_empty_label_files: {grand['non_empty']}")
    print(f"- total_boxes(valid): {grand['boxes']}")
    print(f"- invalid_lines: {grand['invalid']}")

    non_empty_ratio = (grand["non_empty"] / grand["images"] * 100.0) if grand["images"] > 0 else 0.0
    print(f"- non_empty_label_ratio: {non_empty_ratio:.2f}%")
    print("")

    print("[class_distribution(valid boxes)]")
    if total_class_counter:
        for cls_id in sorted(total_class_counter):
            print(f"- class {cls_id}: {total_class_counter[cls_id]}")
    else:
        print("- no valid boxes found")
    print("")

    if all_bad_samples:
        print("[bad_samples]")
        for item in all_bad_samples[: args.show_bad_samples]:
            print(f"- {item}")


if __name__ == "__main__":
    main()
