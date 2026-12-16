"""ROS 3.10 side of the local LeRobot IPC bridge. Execution is opt-in."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import socketserver
import stat
import sys
import threading
import time
import uuid

sys.path.insert(0, '/work/plugins/lerobot_robot_ur3')
from lerobot_robot_ur3.protocol import JOINTS, finite, quaternion_to_6d, decode_action, recv_packet, send_packet, rotation6d_to_quaternion, limit_target, DEFAULT_POLICY_LIMITS
from gripper_feedback_schema import GRIPPER_STATE, GRIPPER_MAX_AGE_S, decode_gripper_state
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


class PolicyBridge(Node):
    def __init__(self, allow_execution=False, node_name='lerobot_policy_bridge'):
        super().__init__(node_name)
        self.allow_execution = allow_execution
        self.lock, self.owner_lock = threading.Lock(), threading.Lock()
        self.latest, self.owner = {}, None
        self.pub = self.create_publisher(String, '/policy/command', 1)
        self.stop_pub = self.create_publisher(String, '/policy/stop', 1)
        self.preview_pub = self.create_publisher(PoseStamped, '/policy/predicted_pose', 1)
        self.limited_pub = self.create_publisher(PoseStamped, '/policy/limited_pose', 1)
        self.diagnostics_pub = self.create_publisher(String, '/policy/prediction', 1)
        self.kinds = {'wrist': ('/cameras/wrist/image_raw', Image),
                      'external': ('/cameras/external/image_raw', Image),
                      'joints': ('/joint_states', JointState), 'tcp': ('/teleop/tcp_actual', PoseStamped),
                      'rtde': ('/teleop/rtde_status', String), 'control': ('/teleop/control_status', String)}
        self.subscriptions_kept = [self.create_subscription(kind, topic, self.receive(key), qos_profile_sensor_data)
                                   for key, (topic, kind) in self.kinds.items()]
        self.subscriptions_kept.append(self.create_subscription(String, GRIPPER_STATE, self.receive('gripper'), qos_profile_sensor_data))
        self.log_time = 0.

    def receive(self, key):
        def callback(msg):
            with self.lock:
                self.latest[key] = time.monotonic(), msg
        return callback

    def snapshot(self, include_gripper_state=False):
        now = time.monotonic()
        with self.lock:
            latest = dict(self.latest)
        missing = [key for key in self.kinds if key not in latest or now-latest[key][0] > .15]
        if missing:
            raise ValueError('Missing/stale live sources: ' + ', '.join(missing))
        ros_now = self.get_clock().now().nanoseconds
        for key in ('wrist', 'external', 'joints', 'tcp'):
            msg = latest[key][1]
            stamp = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            if not 0 <= (ros_now-stamp)/1e9 <= .15:
                raise ValueError('Stale source header: ' + key)
        tcp = latest['tcp'][1]
        if tcp.header.frame_id != 'base':
            raise ValueError('TCP frame must be base')
        joints = latest['joints'][1]
        if len(set(joints.name)) != len(joints.name):
            raise ValueError('duplicate joint names')
        q = dict(zip(joints.name, joints.position))
        position, orientation = tcp.pose.position, tcp.pose.orientation
        state = finite([q[name] for name in JOINTS] + [position.x, position.y, position.z]
                       + quaternion_to_6d([orientation.x, orientation.y, orientation.z, orientation.w]), 15)
        buffers, shape, stamps = [], None, []
        for name in ('wrist', 'external'):
            msg = latest[name][1]
            current_shape = [msg.height, msg.width, 3]
            if msg.encoding != 'rgb8' or msg.step != msg.width*3 or len(msg.data) != msg.height*msg.step:
                raise ValueError('Expected tightly packed rgb8 images')
            if shape is not None and shape != current_shape:
                raise ValueError('Both cameras must have the same shape')
            shape = current_shape
            buffers.append(bytes(msg.data))
            stamps.append(msg.header.stamp.sec*10**9+msg.header.stamp.nanosec)
        if abs(stamps[0]-stamps[1]) > 75_000_000:
            raise ValueError('Camera timestamps differ by more than 75ms')
        control = json.loads(latest['control'][1].data)
        if not 0 <= (ros_now-control['stamp_ns'])/1e9 <= .15:
            raise ValueError('stale control mode')
        rtde = latest['rtde'][1].data
        if rtde not in ('TRACKING', 'IDLE', 'READY_RELEASED', 'PREVIEW', 'PREVIEW_RELEASED'):
            raise ValueError('RTDE not ready: ' + rtde)
        gripper = None
        if 'gripper' in latest and now-latest['gripper'][0] <= GRIPPER_MAX_AGE_S:
            try:
                gripper = decode_gripper_state(latest['gripper'][1].data, ros_now)
            except (ValueError, TypeError):
                if include_gripper_state:
                    raise
        if include_gripper_state:
            if gripper is None:
                raise ValueError('Missing/stale measured /teleop/gripper_state required for state[16]')
            state.append(gripper['position_norm'])
        return {'state': state, 'shape': shape, 'control': control, 'rtde': rtde,
                'gripper_feedback': gripper}, buffers

    def stop_session(self, session, epoch):
        if rclpy.ok() and epoch is not None:
            self.stop_pub.publish(String(data=json.dumps({'session': session, 'epoch': epoch})))

    def action(self, context, request):
        if context['observation'] is None or request.get('observation_id') != context['count']:
            raise ValueError('Action does not refer to the latest observation')
        decoded = decode_action(request['action'])
        execute = request.get('execute', context['execute'])
        if type(execute) is not bool or execute and not context['execute']:
            raise ValueError('Cannot escalate a dry-run connection')
        observation, at = context['observation']
        age = time.monotonic()-at
        now_ns = self.get_clock().now().nanoseconds
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = 'base', self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = decoded['position']
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = decoded['quaternion']
        self.preview_pub.publish(pose)
        fresh, _ = self.snapshot(context.get('include_gripper_state', False))
        limits = fresh['control'].get('policy_limits', DEFAULT_POLICY_LIMITS)
        report = limit_target(decoded, fresh['state'][6:9],
                              rotation6d_to_quaternion(fresh['state'][9:15]), limits)
        limited_pose = PoseStamped()
        limited_pose.header = pose.header
        limited_pose.pose.position.x, limited_pose.pose.position.y, limited_pose.pose.position.z = report['limited']['position']
        limited_pose.pose.orientation.x, limited_pose.pose.orientation.y, limited_pose.pose.orientation.z, limited_pose.pose.orientation.w = report['limited']['quaternion']
        self.limited_pub.publish(limited_pose)
        if execute:
            if 'policy_limits' not in fresh['control']:
                raise ValueError('Rebuild and restart teleop in STOP: control mux has no policy target limiter configuration')
            if not self.allow_execution or age > .25:
                raise ValueError('Execution disabled or inference exceeded 250ms observation deadline')
            control = fresh['control']
            if (control['mode'] != 'POLICY' or control['epoch'] != observation['control']['epoch']
                    or (context['epoch'] is not None and control['epoch'] != context['epoch'])
                    or fresh['rtde'].startswith('PREVIEW')):
                raise ValueError(f"Policy execution blocked: mode={control['mode']}, "
                                 f"reason={control.get('reason')}, rtde={fresh['rtde']}, "
                                 f"current_epoch={control['epoch']}, observation_epoch={observation['control']['epoch']}, "
                                 f"session_epoch={context['epoch']}. Fix the reported cause, then select POLICY "
                                 f"and start a new rollout.")
            context['sequence'] += 1
            context['epoch'] = control['epoch']
            event = {**decoded, 'epoch': control['epoch'], 'session': context['session'],
                     'sequence': context['sequence'], 'stamp_ns': now_ns}
            self.pub.publish(String(data=json.dumps(event, allow_nan=False)))
        self.diagnostics_pub.publish(String(data=json.dumps({**decoded, **report, 'limits': limits, 'execute': execute,
            **({'gripper_filter': request['gripper_filter']} if 'gripper_filter' in request else {}),
            'measured_gripper': fresh.get('gripper_feedback'),
            'observation_age_s': age, 'stamp_ns': now_ns}, allow_nan=False)))
        if time.monotonic()-self.log_time > 1:
            self.log_time = time.monotonic()
            print(f"{'COMMAND' if execute else 'PREVIEW'} target={decoded['position']} "
                                   f"limited={report['limited']['position']} distance={report['distance_m']*100:.2f}cm "
                  f"angle={math.degrees(report['angle_rad']):.2f}deg clipped={report['clipped']} "
                  f"would_STOP={report['reject_reason']} g={decoded['gripper']:.3f}, "
                  f"observation_age={age*1000:.1f}ms", flush=True)
        return {'ok': True, 'execute': execute, 'observation_age_s': age}


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        node = self.server.node
        context = {'session': uuid.uuid4().hex, 'execute': False, 'observation': None,
                   'count': 0, 'sequence': 0, 'epoch': None, 'include_gripper_state': False}
        self.request.settimeout(5.)
        hello = False
        try:
            while rclpy.ok():
                request, buffers = recv_packet(self.request)
                if buffers:
                    raise ValueError('requests must not contain binary buffers')
                op = request.get('op')
                if op == 'hello' and not hello:
                    execute = request.get('execute', False)
                    include_gripper = request.get('include_gripper_state', False)
                    if type(include_gripper) is not bool:
                        raise ValueError('include_gripper_state must be boolean')
                    context['include_gripper_state'] = include_gripper
                    if type(execute) is not bool or execute and not node.allow_execution:
                        raise ValueError('Bridge was started without --allow-execution')
                    with node.owner_lock:
                        if execute and node.owner is not None:
                            raise ValueError('another execution client is connected')
                        if execute:
                            node.owner = context['session']
                    context['execute'], hello = execute, True
                    send_packet(self.request, {'ok': True, 'schema': 1, 'execute': execute})
                elif not hello:
                    raise ValueError('hello must be first')
                elif op == 'observe':
                    observation, buffers = node.snapshot(context['include_gripper_state'])
                    context['count'] += 1
                    context['observation'] = observation, time.monotonic()
                    send_packet(self.request, {'ok': True, **observation, 'observation_id': context['count']}, buffers)
                elif op == 'action':
                    send_packet(self.request, node.action(context, request))
                elif op == 'stop':
                    node.stop_session(context['session'], context['epoch'])
                    send_packet(self.request, {'ok': True})
                    break
                else:
                    raise ValueError('unknown bridge operation')
        except (EOFError, BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        except Exception as exc:
            try:
                send_packet(self.request, {'ok': False, 'error': str(exc)})
            except OSError:
                pass
        finally:
            node.stop_session(context['session'], context['epoch'])
            with node.owner_lock:
                if node.owner == context['session']:
                    node.owner = None


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, default=Path('/data/ipc/ur3_policy.sock'))
    parser.add_argument('--allow-execution', action='store_true')
    args = parser.parse_args()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    if args.socket.exists():
        if not stat.S_ISSOCK(args.socket.stat().st_mode):
            parser.error('socket path is occupied by a non-socket file')
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(args.socket))
            except ConnectionRefusedError:
                args.socket.unlink()
            else:
                parser.error('another policy bridge is already running')
    rclpy.init()
    node = PolicyBridge(args.allow_execution)
    server = Server(str(args.socket), Handler)
    server.node = node
    os.chmod(args.socket, 0o660)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    node.get_logger().info(f'IPC ready: {args.socket}; allow_execution={args.allow_execution}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        server.shutdown()
        server.server_close()
        args.socket.unlink(missing_ok=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
