"""Opt-in DAgger ROS coordinator and IPC endpoint; ordinary policy bridge is unchanged."""
import argparse
import json
import os
from pathlib import Path
import socket
import stat
import threading
import time
import uuid
import socketserver
import rclpy
from std_msgs.msg import String, Bool
from rclpy.qos import QoSProfile, DurabilityPolicy
from ros_policy_bridge import PolicyBridge, Server
from lerobot_robot_ur3.protocol import recv_packet, send_packet
from dagger_state import DaggerState, READY_RTDE


class DaggerBridge(PolicyBridge):
    def __init__(self, allow_execution=False):
        super().__init__(allow_execution, node_name='lerobot_dagger_bridge')
        self.session_lock = threading.RLock()
        self.dagger_context = None
        self.ack_lock = threading.Lock()
        self.acks = {}
        self.mode_request_pub = self.create_publisher(String, '/teleop/control/request', 10)
        self.dagger_status_pub = self.create_publisher(String, '/dagger/status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.subscriptions_kept.append(self.create_subscription(String,
            '/teleop/control/request_status', self.on_ack, 10))
        for key, topic in [('mux_active', '/teleop/active'), ('servo_active', '/teleop/servo/active'),
                           ('clutch', '/vr/right_hand/active')]:
            self.subscriptions_kept.append(self.create_subscription(Bool, topic, self.receive(key), 10))
        self.create_timer(1/30, self.publish_dagger_status)

    def on_ack(self, msg):
        try:
            value = json.loads(msg.data)
            with self.ack_lock:
                self.acks[value['request_id']] = value
                if len(self.acks) > 32:
                    self.acks.pop(next(iter(self.acks)))
        except (ValueError, KeyError, TypeError):
            pass

    def control(self):
        now = time.monotonic()
        ros_ns = self.get_clock().now().nanoseconds
        with self.lock:
            latest = dict(self.latest)
        if any(k not in latest or now-latest[k][0] > .15 for k in ('control', 'rtde')):
            raise ValueError('stale control/RTDE status')
        control = json.loads(latest['control'][1].data)
        if not 0 <= (ros_ns-control['stamp_ns'])/1e9 <= .15:
            raise ValueError('stale control header')
        flags = {k: bool(latest[k][1].data) if k in latest and now-latest[k][0] <= .15 else False
                 for k in ('mux_active', 'servo_active', 'clutch')}
        flags['fresh'] = all(k in latest and now-latest[k][0] <= .15
                             for k in ('mux_active', 'servo_active', 'clutch'))
        return control, latest['rtde'][1].data, flags

    def publish_dagger_status(self):
        with self.session_lock:
            context = self.dagger_context
            if context is None:
                return
            state = context['dagger']
            try:
                control, rtde, flags = self.control()
                state.observe(control, rtde)
                if state.phase == 'human':
                    with self.lock:
                        raw = self.latest.get('clutch')
                    if raw and raw[0] >= context.get('confirmed_at', float('inf')) and raw[1].data is False:
                        context['clutch_release_seen'] = True
                    flags['clutch'] = flags['clutch'] and context.get('clutch_release_seen', False)
                result = state.status(control, rtde, flags['mux_active'], flags['servo_active'], flags['clutch'],
                    pause_confirmed=flags['fresh'] and context.get('clutch_release_seen', False))
            except (ValueError, KeyError, TypeError) as exc:
                state.fault(str(exc))
                result = state.status({'mode': 'UNKNOWN', 'epoch': -1}, 'UNKNOWN')
            result['stamp_ns'] = self.get_clock().now().nanoseconds
            self.dagger_status_pub.publish(String(data=json.dumps(result, allow_nan=False)))
            return result

    def transition(self, context, target, expected_epoch):
        state = context['dagger']
        control, rtde, _ = self.control()
        if type(expected_epoch) is not int or expected_epoch != control['epoch']:
            raise ValueError('obsolete expected_epoch; inspect current status before retrying')
        if target != 'STOP' and (not self.allow_execution or rtde not in READY_RTDE):
            raise ValueError('execution disabled or RTDE not ready: ' + rtde)
        with self.session_lock:
            state.begin(target)
        self.publish_dagger_status()  # No expert labels while a handover is pending.
        request_id = uuid.uuid4().hex
        request = {'request_id': request_id, 'mode': target, 'expected_epoch': expected_epoch,
                   'stamp_ns': self.get_clock().now().nanoseconds}
        self.mode_request_pub.publish(String(data=json.dumps(request)))
        deadline = time.monotonic()+1.
        ack = None
        while time.monotonic() < deadline and rclpy.ok():
            with self.ack_lock:
                ack = self.acks.pop(request_id, None)
            if ack is not None:
                break
            time.sleep(.005)
        if not ack or not ack.get('accepted'):
            state.fault('handover not acknowledged: ' + str(ack))
            # A possibly accepted request is cancelled only if status identifies
            # our request. Never stop a newer external owner's epoch.
            self.cancel_owned_request(context, request_id)
            raise ValueError(state.reason)
        # An accepted acknowledgement proves ownership even if the next status
        # sample is lost. Error cleanup may conditionally cancel exactly this epoch.
        context['pending_epoch'] = ack['epoch']
        while time.monotonic() < deadline:
            control, rtde, _ = self.control()
            if (control['mode'], control['epoch']) == (target, ack['epoch']):
                break
            time.sleep(.005)
        else:
            state.fault('handover status did not confirm acknowledgement')
            self.cancel_owned_request(context, request_id)
            raise ValueError(state.reason)
        with self.session_lock:
            context['epoch'], context['sequence'], context['observation'] = None, 0, None
            context['confirmed_at'] = time.monotonic()
            context['clutch_release_seen'] = False
            state.confirm(target, ack['epoch'])
            context.pop('pending_epoch', None)
        return self.publish_dagger_status()

    def cancel_owned_request(self, context, request_id=None):
        try:
            state = context['dagger']
            if type(context.get('pending_epoch')) is int:
                control = {'epoch': context['pending_epoch'], 'mode': 'UNKNOWN'}
                owns = True
            elif request_id is None:
                # No fresh status is needed to cancel the last confirmed epoch:
                # the mux atomically rejects this STOP if ownership moved on.
                control = {'epoch': state.epoch, 'mode': state.mode}
                owns = type(state.epoch) is int
            else:
                control, _, _ = self.control()
                owns = control.get('transition_request_id') == request_id
            if owns and control['mode'] != 'STOP':
                self.mode_request_pub.publish(String(data=json.dumps({
                    'request_id': uuid.uuid4().hex, 'mode': 'STOP', 'expected_epoch': control['epoch'],
                    'stamp_ns': self.get_clock().now().nanoseconds})))
        except (ValueError, KeyError, TypeError):
            pass

    def action(self, context, request):
        state = context['dagger']
        execute = request.get('execute', context['execute'])
        if execute:
            control, rtde, _ = self.control()
            state.observe(control, rtde)
            if state.phase != 'policy':
                raise ValueError('DAgger execution requires an acknowledged POLICY selection')
        return super().action(context, request)


class DaggerHandler(socketserver.BaseRequestHandler):
    def handle(self):
        node = self.server.node
        context = {'session': uuid.uuid4().hex, 'execute': False, 'observation': None,
                   'count': 0, 'sequence': 0, 'epoch': None, 'include_gripper_state': False}
        hello = False
        self.request.settimeout(5.)
        try:
            while rclpy.ok():
                request, buffers = recv_packet(self.request)
                if buffers:
                    raise ValueError('requests cannot contain binary buffers')
                try:
                    op = request.get('op')
                    if op == 'hello' and not hello:
                        execute = request.get('execute', False)
                        include = request.get('include_gripper_state', False)
                        checkpoint = request.get('checkpoint', '')
                        policy_config = request.get('policy_config', {})
                        if not isinstance(policy_config, dict) or len(json.dumps(policy_config, allow_nan=False)) > 4096:
                            raise ValueError('invalid policy metadata')
                        if (type(execute) is not bool or type(include) is not bool
                                or not isinstance(checkpoint, str) or len(checkpoint) > 4096):
                            raise ValueError('invalid hello')
                        if execute and not node.allow_execution:
                            raise ValueError('bridge was started without --allow-execution')
                        with node.session_lock:
                            if node.dagger_context is not None:
                                raise ValueError('another DAgger session is connected')
                            context.update(execute=execute, include_gripper_state=include,
                                dagger=DaggerState(context['session'], execute, checkpoint, policy_config))
                            node.dagger_context = context
                        hello = True
                        response, reply_buffers = {'ok': True, 'schema': 1, 'dagger': True}, []
                    elif not hello:
                        raise ValueError('hello must be first')
                    elif op == 'status':
                        response, reply_buffers = {'ok': True, 'dagger': node.publish_dagger_status()}, []
                    elif op == 'transition':
                        response, reply_buffers = {'ok': True, 'dagger': node.transition(context,
                            request.get('mode'), request.get('expected_epoch'))}, []
                    elif op == 'fault':
                        context['dagger'].fault('client inference fault: '+str(request.get('reason','unknown'))[:512])
                        node.cancel_owned_request(context)
                        response, reply_buffers = {'ok': True, 'dagger': node.publish_dagger_status()}, []
                    elif op == 'observe':
                        observation, reply_buffers = node.snapshot(context['include_gripper_state'])
                        context['count'] += 1
                        context['observation'] = observation, time.monotonic()
                        response = {'ok': True, **observation, 'observation_id': context['count']}
                    elif op == 'action':
                        response, reply_buffers = node.action(context, request), []
                    elif op == 'stop':
                        node.cancel_owned_request(context)
                        send_packet(self.request, {'ok': True})
                        break
                    else:
                        raise ValueError('unknown DAgger operation')
                    send_packet(self.request, response, reply_buffers)
                except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                    if hello:
                        context['dagger'].fault(str(exc))
                        node.cancel_owned_request(context)
                        node.publish_dagger_status()
                    send_packet(self.request, {'ok': False, 'error': str(exc)})
        except (EOFError, OSError):
            pass
        finally:
            if hello:
                node.cancel_owned_request(context)
                context['dagger'].fault('client disconnected')
                node.publish_dagger_status()
                with node.session_lock:
                    if node.dagger_context is context:
                        node.dagger_context = None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--socket', type=Path, default=Path('/data/ipc/ur3_dagger.sock'))
    p.add_argument('--allow-execution', action='store_true')
    args = p.parse_args()
    args.socket.parent.mkdir(parents=True, exist_ok=True)
    if args.socket.exists():
        if not stat.S_ISSOCK(args.socket.stat().st_mode):
            p.error('socket path is not a socket')
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(args.socket))
            except ConnectionRefusedError:
                args.socket.unlink()
            else:
                p.error('DAgger bridge is already running')
    rclpy.init()
    node = DaggerBridge(args.allow_execution)
    server = Server(str(args.socket), DaggerHandler)
    server.node = node
    os.chmod(args.socket, 0o660)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info('DAgger IPC ready; explicit keyboard selection required')
    try:
        rclpy.spin(node)
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.try_shutdown()
        args.socket.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
