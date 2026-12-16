"""Passive gripper goal tracking; compatible with ROS Python and offline Python."""
import json
import math

GRIPPER_GOAL = "/dataset/gripper_target"


def grip_value(text):
    """Match the Robotiq bridge's default open=0, close=255 mapping."""
    text = text.strip().lower()
    if text in ("open", "release", "0"):
        return 0.
    if text in ("close", "grab", "grip", "1"):
        return 1.
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite gripper target")
    value = round(value * 255) if 0 <= value <= 1 else round(value)
    return max(0, min(255, value)) / 255.


class GripperGoal:
    def __init__(self, source_topic=None):
        self.source_topic = source_topic
        self.g = self.source_ros_ns = None

    def update(self, text, now_ns):
        self.g = grip_value(text)
        self.source_ros_ns = now_ns

    def payload(self, now_ns):
        return json.dumps({"schema": 1, "known": self.g is not None, "g": self.g,
                           "stamp_ns": now_ns, "source_ros_ns": self.source_ros_ns, "source_topic": self.source_topic}, allow_nan=False)


def decode_goal(text):
    goal = json.loads(text)
    if not isinstance(goal, dict) or goal.get("schema") != 1 or type(goal.get("known")) is not bool:
        raise ValueError("invalid gripper goal schema")
    if not goal["known"]:
        return None
    value = goal.get("g")
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("invalid held gripper goal")
    for field in ("stamp_ns", "source_ros_ns"):
        if type(goal.get(field)) is not int or goal[field] <= 0:
            raise ValueError("invalid gripper timestamp")
    if goal["source_ros_ns"] > goal["stamp_ns"]:
        raise ValueError("gripper source timestamp is in the future")
    return goal
