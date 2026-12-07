"""Build the experiment's upper-triangular minute-bin visibility matrix."""
import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from config_data_loader import ACCESS_FILE, END_TIME, GROUND_STATIONS, START_TIME
from data.position_store import _JSONReader, position_records, sha256_file
from stk_visibility import GEO_ACCESS_FILE, SEED_OBJECTS, TIME_FORMAT


def access_records(path):
    with path.open(encoding="utf-8-sig") as stream:
        reader = _JSONReader(stream)
        reader.expect("{")
        while reader.peek() != "}":
            key = reader.value()
            reader.expect(":")
            if key == "access_data":
                reader.expect("[")
                while reader.peek() != "]":
                    yield reader.value()
                    if reader.peek() != "]":
                        reader.expect(",")
                reader.expect("]")
            else:
                value = reader.value()
                if key == "time_interval" and value != f"{START_TIME}/{END_TIME}":
                    raise ValueError(f"Unexpected analysis period in {path}")
            if reader.peek() != "}":
                reader.expect(",")
        reader.expect("}")
        if reader.peek():
            raise ValueError(f"Unexpected trailing JSON in {path}")


def build(data, output, reference, *, include_geo_geo=False):
    if output.exists():
        raise FileExistsError(output)
    position_path = data / "sat_position_data_v2.json"
    metadata, names = {}, []
    for kind, key, value in position_records(position_path):
        if kind == "metadata":
            metadata[key] = value
        elif key not in SEED_OBJECTS:
            names.append(key)
    frame_count = metadata["count"]
    if (frame_count, metadata["time_step"], metadata["start_time"], metadata["stop_time"]) != (
            1441, 60, START_TIME, END_TIME):
        raise ValueError("Unexpected position export time grid")
    if len(names) != 720 or len(set(names)) != 720:
        raise ValueError("Expected 720 unique satellite names")
    node_ids = {name: i for i, name in enumerate(sorted(names) + sorted(GROUND_STATIONS))}
    epoch = datetime.strptime(START_TIME, TIME_FORMAT)
    output.parent.mkdir(parents=True, exist_ok=True)
    shape = (frame_count, len(node_ids), len(node_ids))
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "visibility.npy"
        matrix = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint8, shape=shape, fortran_order=True
        )
        try:
            filenames = [Path(name).name for name in ACCESS_FILE.values()]
            if include_geo_geo:
                filenames.append(GEO_ACCESS_FILE)
            for name in filenames:
                path = data / "access_data" / name
                for record in access_records(path):
                    src, dst = record["src"], record["dst"]
                    if src in SEED_OBJECTS or dst in SEED_OBJECTS:
                        continue
                    i, j = sorted((node_ids[src], node_ids[dst]))
                    if i == j:
                        raise ValueError(f"Self-link in {path}: {src}")
                    for a, b in record["access_interval"]:
                        begin = datetime.strptime(a, TIME_FORMAT)
                        end = datetime.strptime(b, TIME_FORMAT)
                        if end < begin:
                            raise ValueError(f"Reversed interval in {path}: {a}, {b}")
                        first = int((begin - epoch).total_seconds() // 60)
                        last = int((end - epoch).total_seconds() // 60)
                        matrix[max(0, first):max(0, min(frame_count, last + 1)), i, j] = 1
                print(path.name, flush=True)
            matrix.flush()
            if reference:
                other = np.load(reference, mmap_mode="r", allow_pickle=False)
                if other.shape != shape or other.dtype != matrix.dtype:
                    raise ValueError("Reference shape or dtype mismatch")
                mismatch = sum(
                    np.count_nonzero(matrix[t:t + 16] != other[t:t + 16])
                    for t in range(0, frame_count, 16)
                )
                if mismatch:
                    raise ValueError(f"{mismatch} cells differ from the reference")
                print("All cells match the reference", flush=True)
        finally:
            del matrix
        temporary.rename(output)
    print(f"SHA-256: {sha256_file(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/vis_matrix_all_1.npy"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--include-geo-geo", action="store_true",
                        help="Optional GEO-inclusive analysis with a separate output filename")
    args = parser.parse_args()
    if args.include_geo_geo and args.out.name == "vis_matrix_all_1.npy":
        parser.error("Specify a different --out for GEO-inclusive analysis")
    build(args.data, args.out, args.reference, include_geo_geo=args.include_geo_geo)
