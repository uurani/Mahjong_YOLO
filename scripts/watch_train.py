from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [watch-train] {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch YOLO training results.csv and print key metrics periodically."
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        required=True,
        help="Path to runs/detect/<name>/results.csv",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Polling interval seconds.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=120.0,
        help="Exit if file not updated for this many seconds.",
    )
    return parser.parse_args()


def safe_float(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "nan"


def read_last_row(csv_path: Path) -> dict[str, str] | None:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        last_row: dict[str, str] | None = None
        for row in reader:
            last_row = row
    return last_row


def pick(row: dict[str, str], candidates: list[str]) -> str:
    for key in candidates:
        if key in row:
            return row[key]
    return "nan"


def main() -> None:
    args = parse_args()
    csv_path = args.results_csv
    log(
        f"watching results_csv={csv_path}, interval={args.interval}s, "
        f"idle_timeout={args.idle_timeout}s"
    )

    last_mtime = None
    last_epoch_printed = None
    last_update_ts = time.time()

    while True:
        if not csv_path.exists():
            log("results.csv not found yet, waiting...")
            time.sleep(args.interval)
            continue

        mtime = csv_path.stat().st_mtime
        if last_mtime is None or mtime > last_mtime:
            last_mtime = mtime
            last_update_ts = time.time()

            row = read_last_row(csv_path)
            if not row:
                log("results.csv exists but no rows yet.")
                time.sleep(args.interval)
                continue

            epoch_raw = pick(row, ["epoch"])
            try:
                epoch_int = int(float(epoch_raw))
            except ValueError:
                epoch_int = -1

            if epoch_int != last_epoch_printed:
                precision = safe_float(pick(row, ["metrics/precision(B)"]))
                recall = safe_float(pick(row, ["metrics/recall(B)"]))
                map50 = safe_float(pick(row, ["metrics/mAP50(B)"]))
                map5095 = safe_float(pick(row, ["metrics/mAP50-95(B)"]))
                train_box_loss = safe_float(pick(row, ["train/box_loss"]))
                train_cls_loss = safe_float(pick(row, ["train/cls_loss"]))
                train_dfl_loss = safe_float(pick(row, ["train/dfl_loss"]))
                log(
                    f"epoch={epoch_int} "
                    f"precision={precision} recall={recall} "
                    f"mAP50={map50} mAP50-95={map5095} "
                    f"box_loss={train_box_loss} cls_loss={train_cls_loss} dfl_loss={train_dfl_loss}"
                )
                last_epoch_printed = epoch_int

        idle_seconds = time.time() - last_update_ts
        if idle_seconds >= args.idle_timeout:
            log(
                f"no file update for {idle_seconds:.1f}s, exiting watcher. "
                "If training is still running, increase --idle-timeout."
            )
            break

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
