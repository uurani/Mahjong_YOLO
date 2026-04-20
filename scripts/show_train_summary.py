from __future__ import annotations

import argparse
import csv
from pathlib import Path


METRIC_KEYS = (
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print YOLO training summary from results.csv."
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        required=True,
        help="Path to runs/detect/<name>/results.csv",
    )
    return parser.parse_args()


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fmt(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "nan"


def main() -> None:
    args = parse_args()
    csv_path = args.results_csv
    if not csv_path.exists():
        raise FileNotFoundError(f"results.csv not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"results.csv is empty: {csv_path}")

    last = rows[-1]
    last_epoch = to_float(last.get("epoch"))
    print(f"run={csv_path.parent}")
    print(f"epochs={len(rows)} last_epoch={int(last_epoch) if last_epoch is not None else 'nan'}")
    print("")
    print("Last Epoch Metrics")
    for key in METRIC_KEYS:
        print(f"- {key}: {fmt(to_float(last.get(key)))}")

    print("")
    print("Best Metrics (max over all epochs)")
    for key in METRIC_KEYS:
        best_value = None
        best_epoch = None
        for row in rows:
            v = to_float(row.get(key))
            if v is None:
                continue
            if best_value is None or v > best_value:
                best_value = v
                best_epoch = to_float(row.get("epoch"))
        epoch_str = str(int(best_epoch)) if best_epoch is not None else "nan"
        print(f"- {key}: {fmt(best_value)} @ epoch {epoch_str}")


if __name__ == "__main__":
    main()
