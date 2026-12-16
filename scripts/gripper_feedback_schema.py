"""Measured gripper feedback schema shared by ROS bridge and offline conversion."""
import json
import math

GRIPPER_STATE = '/teleop/gripper_state'
GRIPPER_MAX_AGE_S = .25


def decode_gripper_state(text, now_ns, max_age_s=GRIPPER_MAX_AGE_S):
    data = json.loads(text) if isinstance(text,str) else dict(text)
    if data.get('schema') != 1 or data.get('valid') is not True or data.get('activation_status') != 3:
        raise ValueError('gripper feedback is invalid or not active')
    stamp = data.get('stamp_ns')
    if type(stamp) is not int or stamp <= 0 or not -30_000_000 <= now_ns-stamp <= max_age_s*1e9:
        raise ValueError('stale or invalid measured gripper timestamp')
    value = data.get('position_norm')
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('invalid measured gripper position')
    for field,maximum in (('position',255),('requested_position',255),('object_status',3)):
        if type(data.get(field)) is not int or not 0 <= data[field] <= maximum:
            raise ValueError('invalid gripper '+field)
    return data
