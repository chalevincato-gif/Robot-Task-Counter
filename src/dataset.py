"""Local manifest validation and labeled window construction."""
import json
from pathlib import Path
import numpy as np
from .events import grid

def read_manifest(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a nonempty list of recordings")
    seen = set()
    for row in rows:
        rid = row["id"]
        if not isinstance(rid, str) or Path(rid).name != rid or rid in ("", ".", "..") or "\\" in rid or ":" in rid or rid in seen:
            raise ValueError("Invalid or duplicate recording ID")
        seen.add(rid)
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("Expected split train, val or test")
        events = np.asarray(row["events"], dtype=float)
        ranges = np.asarray(row["coverage"], dtype=float)
        if events.ndim != 1 or not np.isfinite(events).all() or (events < 0).any() or (np.diff(events) <= 0).any():
            raise ValueError("Events must be sorted unique finite nonnegative seconds")
        if ranges.ndim != 2 or ranges.shape[1] != 2 or not np.isfinite(ranges).all() or (ranges[:, 0] < 0).any() or (ranges[:, 1] < ranges[:, 0]).any():
            raise ValueError("Invalid coverage intervals")
        if not all(any(a <= t <= b for a,b in ranges) for t in events):
            raise ValueError("Events outside reviewed coverage")
    return rows

def eligible(times, row):
    starts, centers = grid(times)
    keep = np.array([any(a <= t <= b for a,b in row["coverage"]) for t in centers])
    if "uncertain" in row:
        keep &= np.array([not any(a <= t <= b for a,b in row["uncertain"]) for t in centers])
    return starts[keep], centers[keep]

def labels(centers, events, tolerance=.25):
    return np.array([any(abs(t-e) <= tolerance + 1e-9 for e in events) for t in centers], dtype=np.float32)
