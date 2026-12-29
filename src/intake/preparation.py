"""Offline MCAP intake for one reviewed path. No fitting or network access."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from mcap.reader import make_reader
from mcap.records import Chunk, DataEnd, Footer, Message
from mcap.stream_reader import StreamReader, breakup_chunk
from src.data.image_decoder import HEAD_RGB_TOPIC, decode_rgb
from src.data.state_extractor import POSE_TOPIC, OPTIONAL_TOPICS, extract_pose
from src.data.mcap_reader import RawMessage
from src.preprocessing.recording_processor import process_recording

HAND = OPTIONAL_TOPICS[1]
REQUIRED = (HEAD_RGB_TOPIC, POSE_TOPIC, HAND)
WEIGHT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
RESERVE = 256 * 1024**2
MAX_TICKS = 36000
MAX_CHUNK_BYTES = 256 * 1024**2


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stat(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _validate_footer(stream, footer):
    # Footer: 1 byte opcode, 8 bytes length, 2 x 8 byte offsets, 4 byte CRC, magic.
    if stream.read(1):
        raise ValueError("bytes after final MCAP magic")
    end = stream.tell()
    if not footer.summary_crc:
        return False
    start = footer.summary_start or end - 37
    if not (8 <= start <= end - 37):
        raise ValueError("invalid MCAP summary offset")
    stream.seek(start)
    total = end - 12 - start
    crc = 0
    while total:
        block = stream.read(min(total, 1024**2))
        if not block:
            raise ValueError("incomplete summary")
        crc = zlib.crc32(block, crc)
        total -= len(block)
    if crc != footer.summary_crc:
        raise ValueError("MCAP summary CRC failed")
    return True


def _scan(source):
    """Check structural integrity and each required payload, retaining just hand samples."""
    counts = collections.Counter()
    start = end = None
    joint_rows = []
    footer = data_end = None
    chunks = chunk_checks = 0
    with source.open("rb") as stream:
        summary = make_reader(stream).get_summary()
        if not summary or not summary.statistics or not summary.chunk_indexes:
            raise ValueError("complete indexed MCAP summary and statistics required")
        stats = summary.statistics
        duration = stats.message_end_time - stats.message_start_time
        if duration <= 0 or duration // 100_000_000 >= MAX_TICKS:
            raise ValueError("empty log or duration out of supported range (0, 1 hour)")
        channel_map = {}
        for topic in REQUIRED:
            ids = [i for i,c in summary.channels.items()
                   if c.topic == topic and stats.channel_message_counts.get(i, 0)]
            if len(ids) != 1:
                raise ValueError(f"need one active channel for {topic}, found {len(ids)}")
            channel = summary.channels[ids[0]]
            schema = summary.schemas[channel.schema_id].name
            if channel.message_encoding.lower() != "json":
                raise ValueError(f"{topic}: expected JSON")
            if topic == HAND and schema != "hand/StateYinshi":
                raise ValueError(f"{topic}: unverified schema {schema}")
            channel_map[ids[0]] = (topic, schema)
        stream.seek(0)
        reader = StreamReader(stream, emit_chunks=True, validate_crcs=True,
                              record_size_limit=MAX_CHUNK_BYTES)
        for rec in reader.records:
            if isinstance(rec, Footer):
                footer = rec
                continue
            if isinstance(rec, DataEnd):
                if data_end is not None:
                    raise ValueError("repeated MCAP data end")
                data_end = rec
                continue
            if isinstance(rec, Chunk):
                chunks += 1
                chunk_checks += int(bool(rec.uncompressed_crc))
                if rec.uncompressed_size > MAX_CHUNK_BYTES:
                    raise ValueError("chunk exceeds memory policy")
                group = breakup_chunk(rec, validate_crc=True)
            elif isinstance(rec, Message):
                group = (rec,)
            else:
                continue
            if data_end is not None:
                raise ValueError("unexpected messages after data end")
            for msg in group:
                if not isinstance(msg, Message):
                    continue
                if msg.channel_id not in summary.channels:
                    raise ValueError("MCAP channel absent from summary")
                counts[msg.channel_id] += 1
                stamp = msg.log_time
                start = stamp if start is None else min(start,stamp)
                end = stamp if end is None else max(end,stamp)
                if msg.channel_id not in channel_map:
                    continue
                topic, schema = channel_map[msg.channel_id]
                sample = RawMessage(topic,stamp,msg.publish_time,schema,"json",msg.data)
                if topic == HAND:
                    angles = json.loads(msg.data)["joint_angles"]
                    if (not isinstance(angles,list) or len(angles)!=6
                            or not all(type(x) in (float,int) and np.isfinite(x) for x in angles)):
                        raise ValueError(f"invalid hand values at {stamp}")
                    joint_rows.append((stamp,angles))
                elif topic == POSE_TOPIC:
                    extract_pose(sample)
                else:
                    decode_rgb(sample).image.close()
        if footer is None or data_end is None:
            raise ValueError("MCAP incomplete")
        has_summary_crc = _validate_footer(stream, footer)
        if (len(summary.chunk_indexes)!=chunks or chunks!=stats.chunk_count or
                sum(counts.values()) != stats.message_count or
                counts != collections.Counter(stats.channel_message_counts) or
                (start,end)!=(stats.message_start_time,stats.message_end_time)):
            raise ValueError("MCAP statistics disagree with verified messages")
    joint_rows.sort(key=lambda x:x[0])
    if len(joint_rows)<2 or joint_rows[0][0]>=joint_rows[-1][0]:
        raise ValueError("insufficient hand timestamps")
    return joint_rows, dict(origin_ns=start, end_ns=end, duration_s=(end-start)/1e9,
        message_count=stats.message_count, topics=list(REQUIRED),
        topic_counts={topic:counts[i] for i,(topic,_) in channel_map.items()},
        topic_schemas={topic:schema for topic,schema in channel_map.values()},
        chunks=chunks,chunks_with_crc=chunk_checks,summary_crc_checked=has_summary_crc,
        data_crc_checked=bool(data_end.data_section_crc))


def _embed(directory, rows, weights):
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    from PIL import Image
    from io import BytesIO
    data = weights.read_bytes()
    if hashlib.sha256(data).hexdigest()!=WEIGHT_SHA:
        raise ValueError("wrong local ResNet18 SHA-256")
    net=resnet18(weights=None)
    net.load_state_dict(torch.load(BytesIO(data),map_location="cpu",weights_only=True))
    net.fc=torch.nn.Identity()
    net.eval()
    pre=ResNet18_Weights.DEFAULT.transforms()
    rgb=np.empty((len(rows),512),dtype=np.float32)
    with torch.inference_mode():
        for offset in range(0,len(rows),32):
            batch=[]
            for row in rows[offset:offset+32]:
                with Image.open(directory / row["frame_path"]) as im:
                    batch.append(pre(im.convert("RGB")))
            rgb[offset:offset+len(batch)]=net(torch.stack(batch)).numpy()
    if not np.isfinite(rgb).all():
        raise ValueError("non-finite image embedding")
    return rgb


def _align(folder, joint_rows, info, weights):
    rows=[json.loads(line) for line in (folder/"samples.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("no matched head-state samples")
    origin=info["origin_ns"]
    t=np.array([row["relative_time_s"] for row in rows],dtype=np.float64)
    pose=np.array([row["state"] for row in rows],dtype=np.float32)
    if not np.isfinite(pose).all() or pose.shape!=(len(rows),6) or not (np.diff(t)>0).all():
        raise ValueError("invalid pose or timestamps")
    times=np.array([(tick-origin)*1e-9 for tick,_ in joint_rows])
    j=np.searchsorted(times,t).clip(1,len(times)-1)
    j-=np.abs(times[j-1]-t)<=np.abs(times[j]-t)
    hand=np.asarray([joint_rows[i][1] for i in j],dtype=np.float32)
    offsets=times[j]-t
    if np.abs(offsets).max()>.050001 or not np.isfinite(hand).all():
        raise ValueError("hand synchronization error >50 ms or invalid angles; manual review needed")
    image=np.asarray([(x["image_time_ns"]-origin)/1e9 for x in rows])
    pose_delta=np.array([x["offset_s"] for x in rows])
    if max(abs(image-t).max(),abs(pose_delta).max())>.050001:
        raise ValueError("synchronization tolerance violated")
    gaps=np.diff(t)
    info["offsets_ms"]={}
    for key,delta in [("pose_minus_image",pose_delta),("image_minus_grid",image-t),
                      ("hand_minus_grid",offsets),("hand_minus_image",times[j]-image)]:
        info["offsets_ms"][key]=dict(median=float(np.median(delta)*1000),
            p95_abs=float(np.percentile(abs(delta),95)*1000),max_abs=float(max(abs(delta))*1000))
    starts=[n for n in range(0,len(t)-19,5) if abs(t[n+19]-t[n]-1.9)<=1e-5]
    if not starts:
        raise ValueError("no eligible 20-frame windows")
    info.update(windows20=len(starts),first_s=t[0],last_s=t[-1],interior_gaps=int(sum(gaps>.10001)),
                max_step_s=float(gaps.max()),max_hand_stream_gap_s=float(np.diff(times).max()),
                hand_unmatched=0,feature_arch="ImageNet ResNet18 DEFAULT, identity fc, JPEG85, 32 frames/batch")
    with (folder/"samples.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for i,row in enumerate(rows):
            row.update(hand=hand[i].tolist(),hand_time_ns=joint_rows[j[i]][0],
                       hand_offset_s=float(offsets[i]),frame_index=int(round(t[i]*10)))
            f.write(json.dumps(row,allow_nan=False)+"\n")
    for tag,values in (("pose",pose),("hand",hand),("time",t),("rgb",_embed(folder,rows,weights))):
        np.save(folder/(tag+".npy"),values,allow_pickle=False)


def prepare(source:Path,dest:Path,rid:str,weights:Path,*,expected_sha256=None)->dict:
    """Publish only a new per-ID folder, using explicit paths. No source discovery."""
    import torch
    torch.set_num_threads(1)
    source=Path(source).resolve(strict=True)
    weights=Path(weights).resolve(strict=True)
    dest=Path(dest).absolute()
    if not isinstance(rid,str) or not re.fullmatch(r'[\w.-]+',rid) or rid in (".","..") or rid.endswith('.'):
        raise ValueError("expected one valid recording ID")
    if not source.is_file() or not weights.is_file() or source.suffix.lower()!=".mcap":
        raise ValueError("expected a local MCAP and local model weights")
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    if digest(weights)!=WEIGHT_SHA:
        raise ValueError("weights integrity failure")
    begin=time.monotonic()
    fingerprint=_stat(source)
    sha=digest(source)
    if expected_sha256 is not None and sha!=expected_sha256.lower():
        raise ValueError("recording SHA-256 mismatch")
    joint_rows,info=_scan(source)
    if fingerprint!=_stat(source):
        raise RuntimeError("source changed while checking integrity")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".intake-") as tmp:
        folder=Path(tmp)/rid
        report=process_recording(rid,source,Path(tmp))
        if (report["status"]!="complete" or report["limited"] or report["corrupt_messages"]
                or report["origin_ns"]!=info["origin_ns"] or report["end_ns"]!=info["end_ns"]):
            raise ValueError("incomplete, incompatible or corrupt synchronization")
        _align(folder,joint_rows,info,weights)
        if fingerprint!=_stat(source) or digest(source)!=sha:
            raise RuntimeError("source changed during conversion")
        info.update(recording_id=rid,status="complete",source_sha256=sha,weights_sha256=WEIGHT_SHA,
                    compared_external_hash=expected_sha256 is not None,source_bytes=fingerprint[2],
                    sampling_hz=10,matched_samples=report["matched_samples"],unmatched_samples=report["unmatched_samples"],
                    elapsed_s=time.monotonic()-begin,timestamp_basis="MCAP log time",warnings=[])
        if info["unmatched_samples"]:info["warnings"].append("Grid ticks skipped. Never bridge time gaps.")
        if info["chunks_with_crc"]!=info["chunks"]:info["warnings"].append("Some chunks have no optional CRC.")
        if info["offsets_ms"]["hand_minus_image"]["max_abs"]>50:info["warnings"].append("Pairing to the grid permits hand-to-image offsets above 50 ms.")
        (folder/"quality.json").write_text(json.dumps(info,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
        if os.path.lexists(dest):raise FileExistsError(dest)
        folder.rename(dest)
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","dest","weights"):parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--rid",required=True)
    parser.add_argument("--sha256",required=True,help="Trusted SHA256 of this MCAP")
    a=parser.parse_args()
    print(json.dumps(prepare(a.source,a.dest,a.rid,a.weights,expected_sha256=a.sha256)))
