"""Protocol stays importable in ROS Python 3.10 without LeRobot or Torch."""
from importlib.util import find_spec

if find_spec("lerobot") is not None:
    from .robot import UR3ROS, UR3ROSConfig
