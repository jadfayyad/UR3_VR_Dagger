"""Bounded JSON + binary RGB frames. No pickle, ROS, Torch, or NumPy dependency."""
import json
import math
import struct

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
POSE_NAMES = ['tcp_x', 'tcp_y', 'tcp_z', 'rot_c0_x', 'rot_c0_y', 'rot_c0_z',
              'rot_c1_x', 'rot_c1_y', 'rot_c1_z']
STATE_NAMES = JOINTS + POSE_NAMES
ACTION_NAMES = POSE_NAMES + ['gripper_closure']


def finite(values, count):
    if len(values) != count or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                    or not math.isfinite(v) for v in values):
        raise ValueError(f'expected {count} finite numbers')
    return [float(v) for v in values]


def unit(v):
    norm = math.sqrt(sum(x*x for x in v))
    if norm < 1e-6 or not math.isfinite(norm):
        raise ValueError('degenerate rotation representation')
    return [x/norm for x in v]


def rotation6d_to_quaternion(values):
    r = finite(values, 6)
    a = unit(r[:3])
    dot = sum(x*y for x, y in zip(a, r[3:]))
    b = unit([y-dot*x for x, y in zip(a, r[3:])])
    c = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    # Columns are a,b,c, exactly as in bag_dataset.pose_vector.
    m = [[a[i], b[i], c[i]] for i in range(3)]
    trace = m[0][0]+m[1][1]+m[2][2]
    if trace > 0:
        s = 2*math.sqrt(trace+1)
        q = [(m[2][1]-m[1][2])/s, (m[0][2]-m[2][0])/s, (m[1][0]-m[0][1])/s, s/4]
    else:
        i = max(range(3), key=lambda k: m[k][k])
        j, k = (i+1)%3, (i+2)%3
        s = 2*math.sqrt(max(0., 1+m[i][i]-m[j][j]-m[k][k]))
        q = [0., 0., 0., 0.]
        q[i], q[j], q[k], q[3] = s/4, (m[j][i]+m[i][j])/s, (m[k][i]+m[i][k])/s, (m[k][j]-m[j][k])/s
    q = unit(q)
    return [-v for v in q] if q[3] < 0 else q


def quaternion_to_6d(values):
    x, y, z, w = unit(finite(values, 4))
    return [1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w),
            2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)]


def decode_action(values):
    values = finite(values, 10)
    return {'position': values[:3], 'quaternion': rotation6d_to_quaternion(values[3:9]),
            'gripper': max(0., min(1., values[9]))}


DEFAULT_POLICY_LIMITS = dict(target_distance=.03, target_rotation=math.radians(10),
    max_distance=.20, max_rotation=.5, workspace_min=[-.6, -.6, -.01], workspace_max=[.6, .6, 1.])


def limit_target(target, actual_position, actual_quaternion, limits):
    """Preview of the ROS mux's bounded Cartesian target; never changes raw prediction."""
    p = finite(actual_position, 3)
    q = unit(finite(actual_quaternion, 4))
    goal = finite(target['position'], 3)
    r = unit(finite(target['quaternion'], 4))
    linear, angular, reject_linear, reject_angular = finite(
        [limits[k] for k in ('target_distance', 'target_rotation', 'max_distance', 'max_rotation')], 4)
    if min(linear, angular, reject_linear, reject_angular) <= 0 or linear > reject_linear or angular > reject_angular:
        raise ValueError('invalid policy target/rejection limits')
    lo, hi = finite(limits['workspace_min'], 3), finite(limits['workspace_max'], 3)
    delta = [b-a for a, b in zip(p, goal)]
    distance = math.sqrt(sum(x*x for x in delta))
    dot = sum(a*b for a, b in zip(q, r))
    if dot < 0:
        r, dot = [-x for x in r], -dot
    half_angle = math.acos(max(0., min(1., dot)))
    angle = 2*half_angle
    f = min(1., linear/max(distance, 1e-12))
    position = [a+f*d for a,d in zip(p,delta)]
    if angle <= angular:
        quaternion = r
    else:
        fraction = angular/angle
        a = math.sin((1-fraction)*half_angle)/math.sin(half_angle)
        b = math.sin(fraction*half_angle)/math.sin(half_angle)
        quaternion = unit([a*x+b*y for x,y in zip(q,r)])
    reason = None
    if any(not l <= v <= h for v,l,h in zip(goal,lo,hi)):
        reason = 'original target outside workspace'
    elif distance > reject_linear or angle > reject_angular:
        reason = (f'original target too far: distance={distance*100:.2f}cm '
                  f'(limit={reject_linear*100:.2f}cm), angle={math.degrees(angle):.2f}deg '
                  f'(limit={math.degrees(reject_angular):.2f}deg)')
    elif any(not l <= v <= h for v,l,h in zip(position,lo,hi)):
        reason = 'limited target outside workspace'
    return {'limited': {'position': position, 'quaternion': quaternion, 'gripper': target['gripper']},
            'actual': {'position': p, 'quaternion': q}, 'distance_m': distance, 'angle_rad': angle,
            'clipped': distance > linear or angle > angular, 'reject_reason': reason}


def read_exact(sock, size):
    chunks = bytearray()
    while len(chunks) < size:
        block = sock.recv(size-len(chunks))
        if not block:
            raise EOFError('bridge disconnected')
        chunks.extend(block)
    return bytes(chunks)


def send_packet(sock, header, buffers=()):
    header = {**header, 'buffers': [len(b) for b in buffers]}
    encoded = json.dumps(header, allow_nan=False).encode()
    if len(encoded) > 65536 or len(buffers) > 2 or sum(map(len, buffers)) > 8*1024**2:
        raise ValueError('packet too large')
    sock.sendall(struct.pack('!I', len(encoded)) + encoded)
    for data in buffers:
        sock.sendall(data)


def recv_packet(sock):
    size = struct.unpack('!I', read_exact(sock, 4))[0]
    if not 0 < size <= 65536:
        raise ValueError('invalid header length')
    header = json.loads(read_exact(sock, size))
    if not isinstance(header, dict):
        raise ValueError('invalid packet header')
    sizes = header.pop('buffers', [])
    if (not isinstance(sizes, list) or len(sizes) > 2
            or any(type(s) is not int or not 0 <= s <= 4*1024**2 for s in sizes)
            or sum(sizes) > 8*1024**2):
        raise ValueError('invalid binary payload sizes')
    return header, [read_exact(sock, s) for s in sizes]
