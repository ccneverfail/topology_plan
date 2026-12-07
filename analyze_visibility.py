"""Summarize STK access windows by pair, or export windows for a timeline."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

from build_visibility import access_records
from stk_visibility import SEED_OBJECTS, TIME_FORMAT


def write_access_summary(access_path, out_path, windows):
    columns = (["source", "target", "start_utc", "end_utc", "duration_s"] if windows else
               ["source", "target", "windows", "visible_seconds"])
    with out_path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(columns)
        for record in access_records(access_path):
            src, dst = record["src"], record["dst"]
            if src in SEED_OBJECTS or dst in SEED_OBJECTS:
                continue
            intervals = [
                (datetime.strptime(a, TIME_FORMAT), datetime.strptime(b, TIME_FORMAT))
                for a, b in record["access_interval"]
            ]
            if any(end < start for start, end in intervals):
                raise ValueError(f"Reversed access interval for {src} and {dst}")
            if windows:
                writer.writerows((src, dst, start.isoformat(), end.isoformat(),
                                  (end - start).total_seconds()) for start, end in intervals)
            else:
                seconds = sum((end - start).total_seconds() for start, end in intervals)
                writer.writerow((src, dst, len(intervals), seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--windows", action="store_true")
    args = parser.parse_args()
    write_access_summary(args.access, args.out, args.windows)
