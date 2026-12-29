"""Verified Foxglove JPEG JSON decoder for the inspected sample recording."""
from dataclasses import dataclass
import base64
import io
import json


HEAD_RGB_TOPIC='/head/camera/color/image_raw'
WRIST_RGB_TOPICS=('/left/camera/color/image_raw','/right/camera/color/image_raw')


@dataclass(frozen=True)
class DecodedImage:
    topic: str
    log_time_ns: int
    image: object


def decode_rgb(message, verified_mapping=None, resize=None):
    if message.schema_name != 'foxglove.CompressedImage' or message.message_encoding.lower() != 'json':
        raise ValueError('expected verified foxglove.CompressedImage JSON channel')
    if message.topic not in (HEAD_RGB_TOPIC,*WRIST_RGB_TOPICS): raise ValueError('unsupported RGB topic')
    try:
        from PIL import Image,UnidentifiedImageError
    except ImportError as exc: raise RuntimeError('Install Pillow to decode JPEG images') from exc
    try:
        payload=json.loads(message.payload)
        if not isinstance(payload,dict) or payload.get('format') not in ('jpg','jpeg') or not isinstance(payload.get('data'),str): raise ValueError('expected JSON format=jpg and base64 data string')
        raw=base64.b64decode(payload['data'],validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            if source.format != 'JPEG': raise ValueError('image bytes are not JPEG')
            source.load()
            image=source.convert('RGB')
        if image.size != (640,480): raise ValueError(f'unexpected image size {image.size}; inspect this recording before use')
        if resize is not None:
            if len(resize)!=2 or min(resize)<=0: raise ValueError('resize must be positive (width,height)')
            image=image.resize(resize,Image.Resampling.BILINEAR)
        return DecodedImage(message.topic,message.log_time_ns,image)
    except (json.JSONDecodeError,KeyError,TypeError,base64.binascii.Error,UnidentifiedImageError,OSError) as exc:
        raise ValueError(f'corrupt or unsupported JPEG JSON at {message.log_time_ns}: {exc}') from exc
