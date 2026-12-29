"""Stream one recording and publish a manifest after all samples are written."""
import io
import json
import math
from pathlib import Path

from src.data.image_decoder import HEAD_RGB_TOPIC, decode_rgb
from src.data.mcap_reader import iter_messages
from src.data.state_extractor import POSE_TOPIC, extract_pose
from src.data.storage_manager import atomic_write, free_bytes, processing_status, storage_estimate
from src.data.topic_inspector import inspect_recording, save_inspection


def prepare_recording(recording_id, mcap_path, output_root):
    report = inspect_recording(mcap_path)
    save_inspection(Path(output_root) / recording_id / "inspection.json", report)
    return report


def _jpeg(message):
    buffer = io.BytesIO()
    decode_rgb(message, resize=(224, 224)).image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def _grid_messages(messages, origin, period, end):
    previous = None
    target = origin
    for current in messages:
        while target <= min(current.log_time_ns, end):
            candidates = [m for m in (previous, current) if m is not None]
            nearest = min(candidates, key=lambda m: abs(m.log_time_ns - target))
            yield target, nearest if abs(nearest.log_time_ns - target) <= period // 2 else None
            target += period
        previous = current
        if target > end:
            return
    while target <= end:
        yield target, None
        target += period


def process_recording(recording_id, mcap_path, output_root, sampling_hz=10,
                      max_sync_difference_s=.05, *, dry_run=False, max_frames=None,
                      max_seconds=None, resume=False, reserve_bytes=256 * 1024**2):
    if Path(recording_id).name != recording_id or recording_id in ("", ".", ".."):
        raise ValueError("invalid recording ID")
    if not math.isfinite(sampling_hz) or sampling_hz <= 0 or not math.isfinite(max_sync_difference_s) or max_sync_difference_s < 0:
        raise ValueError("invalid sampling rate or synchronization tolerance")
    if (max_frames is not None and max_frames < 1) or (max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0)):
        raise ValueError("processing limits must be positive")
    source = Path(mcap_path)
    output = Path(output_root) / recording_id
    inspection = inspect_recording(source)
    counts = {topic["topic"]: topic["message_count"] for topic in inspection["topics"]}
    if not all(counts.get(topic) for topic in (HEAD_RGB_TOPIC, POSE_TOPIC)):
        raise ValueError("recording requires nonempty head RGB and Cartesian pose topics")
    origin, end = inspection["start_log_time_ns"], inspection["end_log_time_ns"]
    period = round(1e9 / sampling_hz)
    if not period:
        raise ValueError("sampling period is below one nanosecond")
    if max_seconds is not None:
        end = min(end, origin + round(max_seconds * 1e9))
    if max_frames is not None:
        end = min(end, origin + period * (max_frames - 1))
    sizes = []
    from itertools import islice
    from contextlib import closing
    with closing(iter_messages(source, [HEAD_RGB_TOPIC])) as preview:
        for message in islice(preview, 32):
            try:
                sizes.append(len(_jpeg(message)))
            except ValueError:
                continue
    estimate = storage_estimate(source.stat().st_size, sizes, (end-origin)//period+1,
                                output, reserve_bytes)
    if dry_run:
        return estimate
    if not estimate["safe"]:
        raise OSError(f"insufficient storage: {estimate}")
    settings = dict(source_path=str(source.resolve()), source_file_size=source.stat().st_size,
                    source_mtime_ns=source.stat().st_mtime_ns, recording_id=recording_id,
                    sampling_hz=sampling_hz, max_sync_difference_s=max_sync_difference_s,
                    origin_ns=origin, end_ns=end, limited=max_frames is not None or max_seconds is not None)
    status = processing_status(output)
    if status != "absent":
        if not resume or json.loads((output/"settings.json").read_text()) != settings:
            raise FileExistsError(f"{output}: existing output requires matching --resume settings")
        if status == "complete":
            return json.loads((output/"processing.json").read_text())
    else:
        output.mkdir(parents=True)
        atomic_write(output/"settings.json", json.dumps(settings).encode())
    (output/"frames").mkdir(exist_ok=True)
    matched = missing = corrupt = 0
    before = after = None
    with closing(iter_messages(source, [POSE_TOPIC])) as poses, closing(iter_messages(source, [HEAD_RGB_TOPIC])) as images:
        def next_pose():
            nonlocal corrupt
            for message in poses:
                try:
                    return extract_pose(message)
                except ValueError:
                    corrupt += 1
            return None

        after = next_pose()
        with (output/"samples.jsonl.part").open("w", encoding="utf-8") as stream:
            for index, (target, image) in enumerate(_grid_messages(images, origin, period, end)):
                if image is None:
                    missing += 1
                    continue
                while after is not None and after.log_time_ns < image.log_time_ns:
                    before, after = after, next_pose()
                options = [pose for pose in (before, after) if pose is not None]
                state = min(options, key=lambda p: abs(p.log_time_ns-image.log_time_ns), default=None)
                if state is None or abs(state.log_time_ns-image.log_time_ns)/1e9 > max_sync_difference_s:
                    missing += 1
                    continue
                try:
                    jpeg = _jpeg(image)
                except ValueError:
                    corrupt += 1
                    continue
                if free_bytes(output) < reserve_bytes + len(jpeg) + 1024:
                    raise OSError("storage reserve reached; resume after freeing space")
                relative = f"frames/{index:08d}.jpg"
                frame = output/relative
                if not frame.is_file() or frame.read_bytes() != jpeg:
                    atomic_write(frame, jpeg)
                stream.write(json.dumps(dict(recording_id=recording_id, frame_path=relative,
                    relative_time_s=(target-origin)/1e9, image_time_ns=image.log_time_ns,
                    state_time_ns=state.log_time_ns, offset_s=(state.log_time_ns-image.log_time_ns)/1e9,
                    state=state.values)) + "\n")
                matched += 1
    if not matched:
        raise ValueError("no usable synchronized samples")
    (output/"samples.jsonl.part").replace(output/"samples.jsonl")
    report = dict(settings, status="complete", matched_samples=matched, unmatched_samples=missing,
                  corrupt_messages=corrupt, storage=estimate, timestamp_basis="MCAP log time")
    atomic_write(output/"processing.json", json.dumps(report, indent=2).encode())
    return report
