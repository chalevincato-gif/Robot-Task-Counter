"""Verified Cartesian pose JSON extraction; optional channels remain separate."""
import json
import math
from dataclasses import dataclass
POSE_TOPIC='/right/robot_arm/cartesian_pose'
OPTIONAL_TOPICS=('/right/robot_arm/joint_states','/right/hand/state/yinshi')


@dataclass(frozen=True)
class PoseSample:
    topic: str
    log_time_ns: int
    values: tuple[float,float,float,float,float,float]


def extract_pose(message, verified_mapping=None):
    if message.topic != POSE_TOPIC: raise ValueError(f'expected {POSE_TOPIC}')
    if message.message_encoding.lower() != 'json' or message.schema_name != 'robot_arm/CartesianPose': raise ValueError('unexpected pose schema or encoding')
    try:
        payload=json.loads(message.payload)
        values=tuple(float(payload[key]) for key in ('x','y','z','rx','ry','rz'))
    except (json.JSONDecodeError,KeyError,TypeError,ValueError) as exc: raise ValueError(f'invalid pose JSON at {message.log_time_ns}: {exc}') from exc
    if not all(math.isfinite(value) for value in values): raise ValueError('pose contains nonfinite values')
    return PoseSample(message.topic,message.log_time_ns,values)


def extract_optional_state(message, verified_mapping=None):
    if message.topic not in OPTIONAL_TOPICS: raise ValueError('unsupported optional state topic')
    if verified_mapping is None: raise RuntimeError('Optional state payload mapping requires real MCAP verification')
    raise NotImplementedError('Optional state payload mapping has not been verified and implemented')
