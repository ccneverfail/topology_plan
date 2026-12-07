"""Stream satellite JSON into a numeric, read-only mmap cache (no full JSON load)."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np


class FrameCache(OrderedDict):
    """Small LRU cache. Values held by callers are independent of cache eviction."""
    def __init__(self, capacity=4):
        super().__init__()
        self.capacity = max(1, int(capacity))

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.capacity:
            oldest = next(iter(self))
            OrderedDict.__delitem__(self, oldest)


class _JSONReader:
    def __init__(self, stream):
        self.stream, self.buffer, self.eof = stream, "", False
        self.decoder = json.JSONDecoder()

    def fill(self):
        chunk = self.stream.read(65536)
        self.buffer += chunk
        self.eof = not chunk

    def peek(self):
        self.buffer = self.buffer.lstrip()
        while not self.buffer and not self.eof:
            self.fill()
            self.buffer = self.buffer.lstrip()
        return self.buffer[:1]

    def expect(self, char):
        if self.peek() != char:
            raise ValueError(f"Expected JSON {char!r}, got {self.buffer[:40]!r}")
        self.buffer = self.buffer[1:]

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer)
                # A numeric token might end exactly at an input chunk boundary.
                if end == len(self.buffer) and not self.eof:
                    self.fill()
                    continue
                self.buffer = self.buffer[end:]
                return value
            except json.JSONDecodeError:
                if self.eof:
                    raise ValueError("Truncated or invalid position JSON")
                if len(self.buffer) > 64 * 1024 * 1024:
                    raise ValueError("Individual position record exceeds 64 MiB")
                self.fill()


def position_records(path):
    """Yield ('metadata', key, value) or ('satellite', name, record)."""
    with Path(path).open(encoding="utf-8-sig") as f:
        r = _JSONReader(f)
        r.expect("{")
        while r.peek() != "}":
            key = r.value()
            r.expect(":")
            if key == "positions":
                r.expect("{")
                while r.peek() != "}":
                    name = r.value()
                    r.expect(":")
                    yield "satellite", name, r.value()
                    if r.peek() != "}":
                        r.expect(",")
                r.expect("}")
            else:
                yield "metadata", key, r.value()
            if r.peek() != "}":
                r.expect(",")
        r.expect("}")
        if r.peek():
            raise ValueError("Trailing content after position JSON")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_position_store(source, cache_dir):
    """Two bounded passes over satellite records; cache keyed by source content."""
    source = Path(source)
    digest = sha256_file(source)
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"ecef_km_{digest}"
    array_path, meta_path = stem.with_suffix(".npy"), stem.with_suffix(".json")
    if not (array_path.exists() and meta_path.exists()):
        metadata, names, lengths = {}, [], set()
        for kind, key, value in position_records(source):
            if kind == "metadata":
                metadata[key] = value
            else:
                names.append(key)
                lengths.add(len(value["pos"]))
        if not names or len(set(names)) != len(names) or len(lengths) != 1:
            raise ValueError("Missing/duplicate satellites or inconsistent position lengths")
        T = lengths.pop()
        if int(metadata.get("count", -1)) != T or int(metadata.get("time_step", -1)) != 60:
            raise ValueError("Position count mismatch or unsupported sampling interval (expected 60 s)")
        names.sort()
        columns = {name: i for i, name in enumerate(names)}
        tmp = folder / f".{digest}.{uuid.uuid4().hex}.npy"
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float64, shape=(T, len(names), 3))
        for kind, key, value in position_records(source):
            if kind == "satellite":
                xyz = np.asarray(value["pos"], dtype=np.float64)
                if xyz.shape != (T, 3) or not np.isfinite(xyz).all():
                    raise ValueError(f"Invalid ECEF coordinates for {key}")
                arr[:, columns[key], :] = xyz
        arr.flush()
        arr._mmap.close()  # Windows cannot rename a still-mapped file.
        del arr
        if sha256_file(source) != digest:
            tmp.unlink()
            raise ValueError("Position source changed while building cache")
        tmp.replace(array_path)
        metadata.update(names=names, source_sha256=digest, coordinate_system="ECEF/Fixed", units="km")
        temp_meta = folder / f".{digest}.{uuid.uuid4().hex}.json"
        temp_meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_meta.replace(meta_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    arr = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if arr.shape != (metadata["count"], len(metadata["names"]), 3) or metadata["source_sha256"] != digest:
        raise ValueError("Position cache metadata mismatch")
    return arr, metadata
