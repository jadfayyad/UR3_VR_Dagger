import math
import socket
import struct
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'plugins/lerobot_robot_ur3'))
from lerobot_robot_ur3.protocol import decode_action, rotation6d_to_quaternion, quaternion_to_6d, send_packet, recv_packet, limit_target, DEFAULT_POLICY_LIMITS


class ProtocolTests(unittest.TestCase):
    def test_columns_and_quaternion_roundtrip(self):
        for q in ([0., 0., 0., 1.], [0., 0., math.sqrt(.5), math.sqrt(.5)],
                  [1., 0., 0., 0.], [0., 1., 0., 0.], [.5, .5, .5, .5]):
            r = quaternion_to_6d(q)
            restored = rotation6d_to_quaternion(r)
            self.assertAlmostEqual(abs(sum(a*b for a, b in zip(q, restored))), 1.)
        r = quaternion_to_6d([0., 0., math.sqrt(.5), math.sqrt(.5)])
        for a, b in zip(r, [0, 1, 0, -1, 0, 0]): self.assertAlmostEqual(a, b)
        self.assertEqual(decode_action([0., 0., .2, 1., 0., 0., 0., 1., 0., 2.])['gripper'], 1.)

    def test_degenerate_or_nonfinite_rotation_is_rejected(self):
        for r in ([0.]*6, [1.,0.,0.,2.,0.,0.], [float('nan')]*6):
            with self.assertRaises(ValueError): rotation6d_to_quaternion(r)

    def test_limiter_preserves_direction_and_uses_shortest_rotation(self):
        q = [0., 0., -math.sin(.2), -math.cos(.2)]  # Same rotation as +0.4rad about Z.
        target = dict(position=[.096, .128, .2], quaternion=q, gripper=.8)
        report = limit_target(target, [0.,0.,.2], [0.,0.,0.,1.], DEFAULT_POLICY_LIMITS)
        self.assertTrue(report['clipped'])
        self.assertIsNone(report['reject_reason'])
        for v, expected in zip(report['limited']['position'], [.018,.024,.2]):
            self.assertAlmostEqual(v, expected)
        self.assertAlmostEqual(2*math.acos(report['limited']['quaternion'][3]), math.radians(10))
        self.assertEqual(report['limited']['gripper'], .8)
        self.assertEqual(target['position'], [.096,.128,.2])

    def test_limiter_does_not_hide_bad_raw_goals(self):
        for target in (dict(position=[.21,0.,.2], quaternion=[0.,0.,0.,1.], gripper=.5),
                       dict(position=[0.,0.,.2], quaternion=[0.,0.,math.sin(.3),math.cos(.3)], gripper=.5),
                       dict(position=[0.,0.,-.02], quaternion=[0.,0.,0.,1.], gripper=.5)):
            report = limit_target(target, [0.,0.,.1], [0.,0.,0.,1.], DEFAULT_POLICY_LIMITS)
            self.assertIsNotNone(report['reject_reason'])

    def test_binary_packet_and_limits(self):
        a, b = socket.socketpair()
        try:
            send_packet(a, {'ok': True, 'state': [1,2]}, [b'123', b'456'])
            header, buffers = recv_packet(b)
            self.assertEqual(header, {'ok': True, 'state': [1,2]})
            self.assertEqual(buffers, [b'123', b'456'])
            a.sendall(struct.pack('!I', 65537))
            with self.assertRaises(ValueError): recv_packet(b)
        finally:
            a.close(); b.close()


if __name__ == '__main__': unittest.main(verbosity=2)
