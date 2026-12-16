"""LeRobot hardware API; all commands travel through the independent ROS bridge."""
from dataclasses import dataclass
from pathlib import Path
import socket
import numpy as np
from lerobot.robots import Robot, RobotConfig
from .gripper import GripperHysteresis
from .protocol import ACTION_NAMES, STATE_NAMES, finite, recv_packet, send_packet, decode_action


@RobotConfig.register_subclass('ur3_ros')
@dataclass
class UR3ROSConfig(RobotConfig):
    socket_path: str = 'data/ipc/ur3_policy.sock'
    dry_run: bool = True
    width: int = 640
    height: int = 480
    timeout: float = 2.
    warmup_actions: int = 8
    include_gripper_state: bool = False
    gripper_mode: str = "continuous"
    gripper_open_threshold: float = .2
    gripper_close_threshold: float = .5


class UR3ROS(Robot):
    config_class, name = UR3ROSConfig, 'ur3_ros'
    supports_position_hold = False

    def __init__(self, config):
        super().__init__(config)
        self.config, self.sock, self.observation_id = config, None, None
        self.warmup = max(0, config.warmup_actions)
        if config.gripper_mode not in ('continuous', 'hysteresis'):
            raise ValueError('gripper_mode must be continuous or hysteresis')
        self.gripper_filter = (GripperHysteresis(config.gripper_open_threshold, config.gripper_close_threshold)
                               if config.gripper_mode == 'hysteresis' else None)
        self._gripper_epoch = self._gripper_requested = None
        self._gripper_executing = False

    @property
    def state_names(self):
        return STATE_NAMES + (['gripper_actual'] if self.config.include_gripper_state else [])

    @property
    def observation_features(self):
        return {**{name+'.pos': float for name in self.state_names},
                'wrist': (self.config.height, self.config.width, 3),
                'external': (self.config.height, self.config.width, 3)}

    @property
    def action_features(self):
        return {name+'.pos': float for name in ACTION_NAMES}

    @property
    def is_connected(self):
        return self.sock is not None

    @property
    def is_calibrated(self):
        return True

    def calibrate(self):
        pass

    def configure(self):
        pass

    def connect(self, calibrate=True):
        if self.sock is not None:
            raise RuntimeError('already connected')
        self.warmup = max(0, self.config.warmup_actions)
        self._reset_gripper()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.config.timeout)
        try:
            self.sock.connect(str(Path(self.config.socket_path).resolve()))
            self._rpc({'op': 'hello', 'execute': not self.config.dry_run,
                       'include_gripper_state': self.config.include_gripper_state})
        except Exception:
            self.disconnect()
            raise

    def _rpc(self, request):
        if self.sock is None:
            raise RuntimeError('not connected')
        send_packet(self.sock, request)
        header, buffers = recv_packet(self.sock)
        if not header.get('ok'):
            raise RuntimeError(header.get('error', 'bridge request failed'))
        return header, buffers

    def get_observation(self):
        header, buffers = self._rpc({'op': 'observe'})
        state = finite(header['state'], len(self.state_names))
        if len(buffers) != 2 or header['shape'] != [self.config.height, self.config.width, 3]:
            raise ValueError('camera shape does not match trained input')
        if self.gripper_filter is not None:
            feedback = header.get('gripper_feedback')
            if not feedback or feedback.get('valid') is not True:
                raise ValueError('gripper hysteresis requires fresh valid gripper feedback')
            requested = finite([feedback['requested_norm']], 1)[0]
            if not 0 <= requested <= 1:
                raise ValueError('invalid requested gripper position')
            epoch = header['control']['epoch']
            if self.gripper_filter.state is None or epoch != self._gripper_epoch:
                self.gripper_filter.reset(requested)
                self._gripper_executing = False
            self._gripper_epoch, self._gripper_requested = epoch, requested
        self.observation_id = header['observation_id']
        obs = {name+'.pos': v for name, v in zip(self.state_names, state)}
        for name, data in zip(('wrist', 'external'), buffers):
            obs[name] = np.frombuffer(data, dtype=np.uint8).reshape(header['shape']).copy()
        return obs

    def send_action(self, action):
        expected = [name+'.pos' for name in ACTION_NAMES]
        if set(action) != set(expected):
            raise ValueError('action keys/order must match the ten trained TCP/gripper components')
        values = [float(action[name]) for name in expected]
        decoded = decode_action(values)
        execute = not self.config.dry_run and self.warmup == 0
        request = {'op': 'action', 'observation_id': self.observation_id, 'action': values,
                   'execute': execute}
        if self.gripper_filter is not None:
            # Preview decisions must never arm a physical close on the first real tick.
            if execute and not self._gripper_executing:
                self.gripper_filter.reset(self._gripper_requested)
            target = self.gripper_filter.target(decoded['gripper'])
            request['gripper_filter'] = {'mode': 'hysteresis', 'input': decoded['gripper'],
                'output': target, 'open_threshold': self.gripper_filter.open_threshold,
                'close_threshold': self.gripper_filter.close_threshold}
            values[-1] = decoded['gripper'] = target
        header, _ = self._rpc(request)
        if self.gripper_filter is not None:
            # Commit only after the bridge accepts the request.
            self.gripper_filter.reset(decoded['gripper'])
            self._gripper_executing = execute
        self.warmup = max(0, self.warmup-1)
        # Report the gripper command actually clipped into the physical range.
        return {**{name: values[i] for i, name in enumerate(expected)}, expected[-1]: decoded['gripper']}

    def _reset_gripper(self):
        self._gripper_epoch = self._gripper_requested = None
        self._gripper_executing = False
        if self.gripper_filter is not None:
            self.gripper_filter.reset()

    def disconnect(self):
        self._reset_gripper()
        if self.sock is None:
            return
        try:
            self._rpc({'op': 'stop'})
        except (OSError, EOFError, RuntimeError, ValueError):
            pass
        finally:
            self.sock.close()
            self.sock, self.observation_id = None, None
