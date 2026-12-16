"""Passive policy trace: JSONL telemetry + sampled camera JPEGs. Never publishes commands."""
import argparse
from collections import Counter
import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import time
from zoneinfo import ZoneInfo


def analyze(root):
    counts=Counter();predictions=[];faults=[];sent=[];images=[]
    started=None
    with (root/'events.jsonl').open() as source:
        for line in source:
            event=json.loads(line);topic=event['topic'];data=event['data'];stamp=event['ros_ns']
            if started is None:started=stamp
            counts[topic]+=1
            if topic=='/policy/prediction':predictions.append((stamp,data))
            if topic=='/trace/image':images.append((stamp,data))
            if topic in ('/teleop/rtde_status','/teleop/collision_status','/teleop/control_status'):
                text=data if isinstance(data,str) else json.dumps(data)
                if any(word in text for word in ('BLOCKED','REJECTED','FAULT','NOT_READY','TIMEOUT','STALE')):
                    if not faults or (topic,text)!=(faults[-1]['topic'],faults[-1]['reason']):
                        faults.append({'at_s':(stamp-started)/1e9,'topic':topic,'reason':text})
            if topic=='/rosout':
                match=re.search(r'Robotiq position sent: (\d+)',data.get('msg',''))
                if match:sent.append({'at_s':(stamp-started)/1e9,'position':int(match.group(1))})
    executed=[(t,d) for t,d in predictions if d.get('execute')]
    first=executed[0][0] if executed else None
    closes=[];previous=None
    for stamp,data in executed:
        g=float(data['gripper'])
        if previous is not None and g>=.5 and previous<.5:
            nearby=sorted(images,key=lambda x:abs(x[0]-stamp))[:2]
            closes.append({'after_first_command_s':(stamp-first)/1e9,'g':g,'actual':data.get('actual'),
                           'raw_position':data.get('position'),'images':[d for _,d in nearby]})
        previous=g
    summary={'topics':dict(counts),'predictions':len(predictions),'execution_requests':len(executed),
             'clipped_execution_requests':sum(bool(d.get('clipped')) for _,d in executed),
             'gripper_min_mean_max':None if not executed else [min(d['gripper'] for _,d in executed),
                 sum(d['gripper'] for _,d in executed)/len(executed),max(d['gripper'] for _,d in executed)],
             'initial_recorded_execution_g':executed[0][1]['gripper'] if executed else None,
             'preview_requests_before_first_execution':sum(not d.get('execute') and first is not None and t<first for t,d in predictions),
             'closing_transitions':closes,'faults':faults[-100:],'robotiq_sent':sent,
             'camera_snapshots':len(images),
             'notes':['execute marks a request sent to the mux, not proof of physical execution.',
                      'Robotiq sent positions are socket commands, not measured finger feedback.',
                      'Images are sampled; task correctness requires visual review.',
                      'An initially high recorded g is not an observed open-to-close transition; recording may start mid-rollout.']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('robotiq_sent','topics')},indent=2),flush=True)
    return summary


def record(args):
    import threading
    import cv2
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
    from std_msgs.msg import String,Bool,Int8
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import JointState,Image
    from rcl_interfaces.msg import Log
    name=args.name or datetime.datetime.now(ZoneInfo('Europe/Moscow')).strftime('policy_%Y%m%d_%H%M%S')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('Invalid trace name')
    root=args.root/name;root.mkdir(parents=True,exist_ok=False)
    (root/'images').mkdir()
    rclpy.init();node=Node('passive_policy_trace');done=threading.Event()
    signal.signal(signal.SIGINT,lambda *_:done.set());signal.signal(signal.SIGTERM,lambda *_:done.set())
    stream=(root/'events.jsonl').open('x',buffering=65536);counts=Counter();last_image={}
    metadata={'name':name,'duration_limit_s':args.duration,'camera_fps':args.camera_fps,
              'ros_domain_id':os.getenv('ROS_DOMAIN_ID'),'passive':True,'started_unix_ns':time.time_ns()}
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')

    def emit(topic,data):
        stream.write(json.dumps({'ros_ns':node.get_clock().now().nanoseconds,'topic':topic,'data':data},allow_nan=False)+'\n')
        counts[topic]+=1

    def callback(topic,kind):
        def receive(msg):
            if kind is String:
                try:data=json.loads(msg.data)
                except (ValueError,TypeError):data=msg.data
            elif kind in (Bool,Int8):data=msg.data
            elif kind is PoseStamped:
                p,q=msg.pose.position,msg.pose.orientation
                data={'stamp_ns':msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,'frame':msg.header.frame_id,
                      'position':[p.x,p.y,p.z],'quaternion':[q.x,q.y,q.z,q.w]}
            elif kind is JointState:
                data={'stamp_ns':msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,'name':list(msg.name),
                      'position':list(msg.position),'velocity':list(msg.velocity)}
            elif kind is Log:data={'name':msg.name,'level':msg.level,'msg':msg.msg}
            emit(topic,data)
        return receive

    def camera(topic):
        def receive(msg):
            now=time.monotonic()
            if not args.camera_fps or now-last_image.get(topic,-math.inf)<1/args.camera_fps:return
            last_image[topic]=now
            if msg.encoding not in ('rgb8','bgr8'):return
            raw=np.frombuffer(msg.data,dtype=np.uint8).reshape(msg.height,msg.step)[:,:msg.width*3].reshape(msg.height,msg.width,3)
            bgr=cv2.cvtColor(raw,cv2.COLOR_RGB2BGR) if msg.encoding=='rgb8' else raw
            stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
            path=Path('images')/f'{topic.split("/")[2]}_{stamp}.jpg'
            if not cv2.imwrite(str(root/path),bgr,[cv2.IMWRITE_JPEG_QUALITY,85]):raise OSError('Cannot write camera JPEG')
            emit('/trace/image',{'source':topic,'stamp_ns':stamp,'path':str(path)})
        return receive

    topics={t:String for t in ('/policy/prediction','/policy/command','/policy/stop','/policy/target_status',
        '/teleop/control_status','/teleop/control_mode','/teleop/gripper_command','/team_1/gripper_command',
        '/dataset/gripper_target','/teleop/gripper_state','/teleop/rtde_status','/teleop/collision_status','/teleop/tracking_status',
        '/teleop/pose_status','/teleop/rtde_diagnostics')}
    topics.update({t:PoseStamped for t in ('/policy/predicted_pose','/policy/limited_pose','/teleop/target_pose','/teleop/tcp_actual')})
    topics.update({'/joint_states':JointState,'/teleop/active':Bool,'/teleop/servo/active':Bool,'/teleop/servo/status':Int8,'/rosout':Log})
    kept=[]
    for topic,kind in topics.items():
        qos=QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL) if topic=='/teleop/collision_status' else qos_profile_sensor_data
        kept.append(node.create_subscription(kind,topic,callback(topic,kind),qos))
    for topic in ('/cameras/wrist/image_raw','/cameras/external/image_raw'):
        if args.camera_fps:kept.append(node.create_subscription(Image,topic,camera(topic),qos_profile_sensor_data))
    started=time.monotonic();last_flush=started
    print(f'TRACE_READY {root} duration={args.duration}s passive=True',flush=True)
    try:
        while rclpy.ok() and not done.is_set() and time.monotonic()-started<args.duration:
            rclpy.spin_once(node,timeout_sec=.1)
            if time.monotonic()-last_flush>1:stream.flush();last_flush=time.monotonic()
    finally:
        stream.flush();stream.close();node.destroy_node();rclpy.try_shutdown()
        metadata.update(finished_unix_ns=time.time_ns(),counts=dict(counts))
        (root/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        analyze(root)
        print(f'TRACE_SAVED {root}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);commands=ap.add_subparsers(dest='command',required=True)
    p=commands.add_parser('record');p.add_argument('--root',type=Path,default=Path('/data/traces'))
    p.add_argument('--name');p.add_argument('--duration',type=float,default=180);p.add_argument('--camera-fps',type=float,default=2)
    p=commands.add_parser('analyze');p.add_argument('root',type=Path)
    args=ap.parse_args()
    if args.command=='analyze':analyze(args.root)
    else:
        if not math.isfinite(args.duration) or args.duration<=0 or not 0<=args.camera_fps<=10:ap.error('Invalid duration or camera FPS')
        record(args)


if __name__=='__main__':main()
