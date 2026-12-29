"""Read-only streaming MCAP access. Payloads remain opaque until schema verification."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RawMessage:
    topic: str
    log_time_ns: int
    publish_time_ns: int
    schema_name: str | None
    message_encoding: str
    payload: bytes


def iter_messages(path, topics=None):
    try: from mcap.reader import make_reader
    except ImportError as exc: raise RuntimeError("Install optional 'mcap' dependency to read recordings") from exc
    path=Path(path)
    with path.open('rb') as stream:
        reader=make_reader(stream)
        for schema,channel,message in reader.iter_messages(topics=list(topics) if topics else None):
            yield RawMessage(channel.topic,message.log_time,message.publish_time,schema.name if schema else None,channel.message_encoding,message.data)
