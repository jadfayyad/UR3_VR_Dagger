"""Run inside an isolated ROS container, never on the real robot domain.

Exercises actual button daemon, rosbag subprocesses, duplicate delivery, and shutdown.
"""
import json
import argparse
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from array import array

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_gripper import GripperGoal, GRIPPER_GOAL
from record_toggle import TOGGLE_TOPIC, STATUS_TOPIC

args=argparse.ArgumentParser();args.add_argument('--dagger',action='store_true');args=args.parse_args()
root = Path(tempfile.mkdtemp(prefix='button-integration-',dir='/test'))
config = root / 'recording.json'
config.write_text(json.dumps({'task': 'isolated button integration test'}))
output = root / ('bags_dagger' if args.dagger else 'bags')
script = '/test/scripts/record_toggle.py'
rclpy.init()
node = Node('button_test_fixture')
kinds = {'/cameras/wrist/image_raw': Image, '/cameras/external/image_raw': Image,
         '/joint_states': JointState, '/teleop/tcp_actual': PoseStamped,
         '/teleop/active': Bool, '/teleop/servo/active': Bool, '/teleop/rtde_status': String,
         GRIPPER_GOAL: String}
if args.dagger:
    kinds['/dagger/status']=String
    kinds['/policy/prediction']=String
provenance_ready = not args.dagger
pubs = {topic: node.create_publisher(kind, topic, 10) for topic, kind in kinds.items()}
button = node.create_publisher(String, TOGGLE_TOPIC, 10)
status = {}
def on_status(msg):
    status.clear()
    status.update(json.loads(msg.data))
sub = node.create_subscription(String, STATUS_TOPIC, on_status, 10)
goal = GripperGoal()
goal.update('0.0', node.get_clock().now().nanoseconds)

def publish():
    now = node.get_clock().now()
    for topic, pub in pubs.items():
        kind = kinds[topic]
        if topic=='/dagger/status' and not provenance_ready:
            continue
        if kind is Image:
            msg = Image(); msg.header.stamp = now.to_msg()
            msg.height = msg.width = 16; msg.encoding = 'rgb8'; msg.step = 48
            msg.data = array('B', bytes(16*16*3))
        elif kind is JointState:
            msg = JointState(); msg.header.stamp = now.to_msg()
            msg.name = ['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
            msg.position = [0.] * 6
        elif kind is PoseStamped:
            msg = PoseStamped(); msg.header.stamp = now.to_msg(); msg.header.frame_id = 'base'
            msg.pose.orientation.w = 1.
        elif kind is Bool:
            msg = Bool(data=False)
        elif topic in ('/dagger/status','/policy/prediction'):
            msg = String(data=json.dumps({'schema':1,'phase':'policy','expert':False}))
        elif topic == GRIPPER_GOAL:
            msg = String(data=goal.payload(now.nanoseconds))
        else:
            msg = String(data='IDLE')
        pub.publish(msg)

def wait_for(predicate, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        publish()
        rclpy.spin_once(node, timeout_sec=.02)
        if predicate(): return
        time.sleep(.01)
    raise AssertionError('Timed out waiting; last status: ' + repr(status))

def keep_streaming(seconds):
    deadline = time.monotonic() + seconds
    wait_for(lambda: time.monotonic() >= deadline, seconds + 1)

def press(number):
    button.publish(String(data=json.dumps({'schema':1,'session':'a'*32,'sequence':number,
                                         'stamp_ns':node.get_clock().now().nanoseconds})))

log = (root/'daemon.log').open('w')
daemon_args=[sys.executable,script,'--config',str(config),'--output-root',str(output)]
if args.dagger:daemon_args.append('--dagger')
process = subprocess.Popen(daemon_args,stdout=log,stderr=subprocess.STDOUT)
try:
    if args.dagger:
        keep_streaming(.4)
        assert status.get('ready') is not True
        provenance_ready = True
    wait_for(lambda: status.get('ready') is True)
    assert status['collection_mode']==('dagger' if args.dagger else 'demonstration')
    duplicate = subprocess.run([sys.executable,script,'--config',str(config),'--output-root',str(output)],
                               capture_output=True,text=True,timeout=5)
    assert duplicate.returncode == 2 and 'already owns' in duplicate.stderr
    opposite=[sys.executable,script,'--config',str(config),'--output-root',str(root/'other_bags')]
    if not args.dagger:opposite.append('--dagger')
    rival=subprocess.run(opposite,capture_output=True,text=True,timeout=5)
    assert rival.returncode==2 and 'already owns B input' in rival.stderr
    for episode, start_seq in (('demo1',1),('demo2',3)):
        press(start_seq)
        wait_for(lambda: status.get('state')=='recording' and status.get('episode')==episode)
        press(start_seq)  # duplicate must not stop recording
        keep_streaming(.4)
        assert status['state']=='recording'
        press(start_seq+1)
        wait_for(lambda: status.get('state')=='idle' and status.get('episode')==episode)
        press(start_seq+1)  # duplicate stop must not create the next episode
        keep_streaming(.2)
        assert status['state']=='idle'
        metadata = json.loads((output/episode/'episode.json').read_text())
        assert metadata['recorder_exit_code']==0 and not metadata['missing_training_data']
        assert metadata['task']=='isolated button integration test'
        assert metadata['start_button_event']['sequence']==start_seq
        assert metadata['stop_button_event']['sequence']==start_seq+1
        assert metadata['message_counts']['/cameras/wrist/image_raw']>2
        if args.dagger:
            assert metadata['collection_mode']=='dagger'
            assert '/dagger/status' in metadata['topics'] and '/policy/prediction' in metadata['topics']
            assert metadata['message_counts']['/dagger/status']>2
            assert metadata['message_counts']['/policy/prediction']>2
        else:
            assert metadata['collection_mode']=='demonstration'
        assert metadata['source_contract']=='control_status_epoch_v1'
    assert sorted(p.name for p in output.iterdir() if p.is_dir())==['demo1','demo2']
    press(5)
    wait_for(lambda: status.get('state')=='recording' and status.get('episode')=='demo3')
    keep_streaming(.3)
    process.send_signal(signal.SIGTERM)
    wait_for(lambda: process.poll() is not None,15)
    assert process.returncode==0
    metadata = json.loads((output/'demo3'/'episode.json').read_text())
    assert metadata['stop_reason']=='button service shutdown'
    assert metadata['recorder_exit_code']==0 and not metadata['missing_training_data']
    print(('DAGGER ' if args.dagger else 'ORDINARY ')+'PASS: B start/stop x2, duplicate/reordered protection, numbering, task, complete rosbag finalization, single-service lock, shutdown while recording')
    print('Test data:', root)
finally:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=55)
    log.close()
    node.destroy_node(); rclpy.shutdown()
