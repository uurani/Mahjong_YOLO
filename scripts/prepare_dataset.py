from __future__ import annotations

import argparse
import random
import shutil
from datetime import datetime
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [prepare-dataset] {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split YOLO raw images/labels into train/val/test folders."
    )
    parser.add_argument(
        "--images-raw",
        type=Path,
        default=None,
        help="Raw images directory. If omitted, auto-detect dataset/images/raw or dataset/images/rw.",
    )
    parser.add_argument(
        "--labels-raw",
        type=Path,
        default=None,
        help="Raw labels directory. If omitted, auto-detect dataset/labels/raw or dataset/labels/rw.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset"),
        help="Dataset root directory containing images/labels and dataset.yaml.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--allow-missing-label",
        action="store_true",
        default=True,
        help="(Legacy, default enabled) Allow missing raw label file and generate an empty one.",
    )
    parser.add_argument(
        "--strict-labels",
        action="store_true",
        help="Require every raw image to have a same-name raw label file.",
    )
    parser.add_argument(
        "--clear-output",
        action="store_true",
        help="Clear existing train/val/test images+labels before splitting.",
    )
    return parser.parse_args()


def ensure_split_dirs(dataset_root: Path) -> None:
    for split in SPLITS:
        (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def clear_split_dirs(dataset_root: Path) -> None:
    for split in SPLITS:
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if image_dir.exists():
            shutil.rmtree(image_dir)
        if label_dir.exists():
            shutil.rmtree(label_dir)
    ensure_split_dirs(dataset_root)


def collect_images(images_raw: Path) -> list[Path]:
    return sorted([p for p in images_raw.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def calc_split_counts(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, int]:
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    ratio_sum = sum(ratios.values())
    if ratio_sum <= 0:
        raise ValueError("sum of ratios must be > 0")

    normalized = {k: v / ratio_sum for k, v in ratios.items()}
    counts = {k: int(total * normalized[k]) for k in SPLITS}
    remainder = total - sum(counts.values())
    order = sorted(SPLITS, key=lambda s: normalized[s], reverse=True)
    for i in range(remainder):
        counts[order[i % len(order)]] += 1

    # Ensure validation split is not empty when dataset is large enough.
    # Ultralytics training requires val images to exist by default.
    if total >= 2 and counts["val"] == 0:
        donor = "train" if counts["train"] > 1 else "test"
        if counts[donor] > 0:
            counts[donor] -= 1
            counts["val"] += 1
    return counts


def copy_pair(
    image_src: Path,
    image_rel: Path,
    labels_raw: Path,
    image_dst_dir: Path,
    label_dst_dir: Path,
    allow_missing_label: bool,
) -> None:
    label_rel = image_rel.with_suffix(".txt")
    label_src = labels_raw / label_rel
    image_dst = image_dst_dir / image_rel
    label_dst = label_dst_dir / label_rel

    image_dst.parent.mkdir(parents=True, exist_ok=True)
    label_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_src, image_dst)
    if label_src.exists():
        shutil.copy2(label_src, label_dst)
        return

    if allow_missing_label:
        label_dst.write_text("", encoding="utf-8")
        return

    raise FileNotFoundError(f"missing label: {label_src}")


def main() -> None:
    args = parse_args()
    if args.strict_labels:
        args.allow_missing_label = False

    dataset_root = args.dataset_root.resolve()
    images_raw_candidates = [Path("dataset/images/raw"), Path("dataset/images/rw")]
    labels_raw_candidates = [Path("dataset/labels/raw"), Path("dataset/labels/rw")]

    images_raw = (
        args.images_raw.resolve()
        if args.images_raw is not None
        else next((p.resolve() for p in images_raw_candidates if p.exists()), images_raw_candidates[0].resolve())
    )
    labels_raw = (
        args.labels_raw.resolve()
        if args.labels_raw is not None
        else next((p.resolve() for p in labels_raw_candidates if p.exists()), labels_raw_candidates[0].resolve())
    )

    log(
        "start with "
        f"images_raw={images_raw}, labels_raw={labels_raw}, dataset_root={dataset_root}, "
        f"ratios=({args.train_ratio},{args.val_ratio},{args.test_ratio}), seed={args.seed}, "
        f"allow_missing_label={args.allow_missing_label}, clear_output={args.clear_output}"
    )

    if not images_raw.exists():
        raise FileNotFoundError(f"images_raw not found: {images_raw}")
    if not labels_raw.exists() and not args.allow_missing_label:
        raise FileNotFoundError(
            f"labels_raw not found: {labels_raw} (do not pass --strict-labels to auto-create empty labels)"
        )
    labels_raw.mkdir(parents=True, exist_ok=True)
    dataset_root.mkdir(parents=True, exist_ok=True)

    if args.clear_output:
        clear_split_dirs(dataset_root)
    else:
        ensure_split_dirs(dataset_root)

    images = collect_images(images_raw)
    total = len(images)
    if total == 0:
        raise RuntimeError(f"no images found in {images_raw}")

    rng = random.Random(args.seed)
    rng.shuffle(images)
    counts = calc_split_counts(total, args.train_ratio, args.val_ratio, args.test_ratio)

    split_to_images: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    start = 0
    for split in SPLITS:
        end = start + counts[split]
        split_to_images[split] = images[start:end]
        start = end

    for split in SPLITS:
        image_dst_dir = dataset_root / "images" / split
        label_dst_dir = dataset_root / "labels" / split
        copied = 0
        for image_src in split_to_images[split]:
            image_rel = image_src.relative_to(images_raw)
            copy_pair(image_src, image_rel, labels_raw, image_dst_dir, label_dst_dir, args.allow_missing_label)
            copied += 1
        log(f"{split}: copied images={copied}, labels={copied}")

    log(
        "done. "
        f"total={total}, train={len(split_to_images['train'])}, "
        f"val={len(split_to_images['val'])}, test={len(split_to_images['test'])}"
    )


if __name__ == "__main__":
    main()
