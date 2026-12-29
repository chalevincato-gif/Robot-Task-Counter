"""MCAP summary inspection without decoding payloads or loading messages into RAM."""
import json
from pathlib import Path


def inspect_recording(path):
    try: from mcap.reader import make_reader
    except ImportError as exc: raise RuntimeError("Install optional 'mcap' dependency to inspect recordings") from exc
    path=Path(path)
    with path.open('rb') as stream:
        reader=make_reader(stream); summary=reader.get_summary()
        if summary is None: raise ValueError("MCAP summary unavailable; an indexed/complete recording is required")
        stats=summary.statistics
        counts=stats.channel_message_counts if stats else {}
        topics=[]
        for channel in summary.channels.values():
            schema=summary.schemas.get(channel.schema_id)
            topics.append({'topic':channel.topic,'schema_name':schema.name if schema else None,'schema_encoding':schema.encoding if schema else None,'message_encoding':channel.message_encoding,'message_count':counts.get(channel.id,0),'empty':counts.get(channel.id,0)==0})
        start=stats.message_start_time if stats else None; end=stats.message_end_time if stats else None
        return {'file_path':str(path.resolve()),'file_size_bytes':path.stat().st_size,'start_log_time_ns':start,'end_log_time_ns':end,'duration_s':(end-start)/1e9 if start is not None and end is not None else None,'topics':sorted(topics,key=lambda x:x['topic'])}


def save_inspection(path, report):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
