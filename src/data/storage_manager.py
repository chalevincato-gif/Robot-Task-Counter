"""Disk preflight and atomic publishing for recording artifacts."""
import os
import shutil
from pathlib import Path


def free_bytes(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def atomic_write(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def storage_estimate(source_bytes, sizes, frames, destination, reserve):
    if not sizes or frames < 0 or reserve < 0:
        raise ValueError("storage estimate needs measured JPEGs and nonnegative limits")
    images = max(sizes) * frames
    features = frames * 512 * 4
    working = max(sizes) + frames * 1024
    free = free_bytes(destination)
    return dict(original_bytes=source_bytes, processed_image_bytes=images,
                feature_cache_bytes=features, temporary_bytes=working,
                available_bytes=free, reserve_bytes=reserve,
                safe=free >= images + working + reserve,
                sample_jpeg_bytes=sizes)


def processing_status(path):
    path = Path(path)
    if not path.exists():
        return "absent"
    return "complete" if (path / "processing.json").is_file() else "incomplete"
