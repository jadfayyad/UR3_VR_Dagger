"""Export confirmed human motion and released pauses from a mixed DAgger bag."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores,get_typestore
import bag_dataset as base
from actual_tcp_actions import actual_action_rows

DAGGER = '/dagger/status'
CONTROL = '/teleop/control_status'
SOURCE_TOPICS = [DAGGER, CONTROL, base.ACTIVE, base.SERVO_ACTIVE, base.CLUTCH, base.STATUS]


def source_events(path):
    with AnyReader([base.bag_path(path)],default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        connections=[c for c in reader.connections if c.topic in SOURCE_TOPICS]
        if not connections:
            return
        for c,t,raw in reader.messages(connections=connections):
            msg=reader.deserialize(raw,c.msgtype)
            try:
                value=json.loads(msg.data) if c.topic in (DAGGER,CONTROL) else msg.data
            except (ValueError,TypeError):
                value=None
            yield c.topic,t,value


def expert_key(latest, tick, max_age_ns, allow_pause=False):
    """Require a confirmed VR epoch plus consistent motion or explicitly armed pause."""
    if any(t not in latest or not 0<=tick-latest[t][0]<=max_age_ns for t in SOURCE_TOPICS):
        return None,'missing/stale source provenance'
    d,c=latest[DAGGER][1],latest[CONTROL][1]
    if not isinstance(d,dict) or not isinstance(c,dict):
        return None,'invalid source provenance'
    try:
        if any(type(x['stamp_ns']) is not int or not 0<=tick-x['stamp_ns']<=max_age_ns for x in (d,c)):
            return None,'stale source header'
        if (d.get('schema') not in (1,2) or d.get('phase')!='human'
                or d.get('execute') is not True or d.get('mode')!='VR' or c.get('mode')!='VR'
                or type(d.get('epoch')) is not int or d['epoch']!=c.get('epoch')
                or d.get('expected_epoch')!=d['epoch']):
            return None,'not confirmed human control'
        if (not isinstance(d.get('session'),str) or not d['session']
                or type(d.get('intervention_id')) is not int or d['intervention_id']<1):
            return None,'invalid intervention identity'
        motion = (d.get('expert') is True and (d['schema']==1 or d.get('expert_motion') is True) and all(latest[t][1] is True
                  for t in (base.ACTIVE,base.SERVO_ACTIVE,base.CLUTCH))
                  and latest[base.STATUS][1]=='TRACKING')
        pause = (allow_pause and all(latest[t][1] is False
                 for t in (base.ACTIVE,base.SERVO_ACTIVE,base.CLUTCH))
                 and latest[base.STATUS][1] in ('IDLE','READY_RELEASED')
                 and (d['schema']==1 or d.get('expert_pause') is True and d.get('expert') is True))
        if not (motion or pause):
            return None,'human selected but not confirmed motion/pause'
        return (d['session'],d['intervention_id'],d['epoch']),None
    except (KeyError,TypeError):
        return None,'invalid source provenance'


def expert_samples(path, fps, max_age, include_pauses=True):
    provenance=iter(source_events(path));pending=next(provenance,None);latest={}
    human_key=None; human_since=None
    for tick,frame,reason in base.frames(path,fps,max_age,include_gripper_state=True,action_source='actual_next'):
        while pending is not None and pending[1]<=tick:
            topic,t,value=pending;latest[topic]=t,value
            if topic==DAGGER:
                key = ((value.get('session'),value.get('intervention_id'),value.get('epoch'))
                       if isinstance(value,dict) and value.get('phase')=='human' else None)
                if key!=human_key:
                    human_key=key;human_since=t if key is not None else None
            pending=next(provenance,None)
        # For schema 1, reconstruct a release observed *after* human confirmation.
        # Mode selection or a stale pre-handover released sample is insufficient.
        release = latest.get(base.CLUTCH)
        pause_armed = (include_pauses and human_since is not None and release is not None
                       and release[0]>=human_since and release[1] is False)
        key,source_reason=expert_key(latest,tick,round(max_age*1e9),allow_pause=pause_armed)
        if key is None or frame is None:
            yield tick,None,source_reason or reason,None
        else:
            yield tick,frame,None,key


def inspect(path, fps, max_age, min_frames, include_pauses=True):
    windows=[];excluded=Counter();current=None;previous=None;policies={}
    for topic,t,value in source_events(path):
        if topic==DAGGER and isinstance(value,dict) and isinstance(value.get('session'),str):
            policies[value['session']]={k:value.get(k) for k in ['session','checkpoint','policy_config']}
    for tick,frame,reason,key in expert_samples(path,fps,max_age,include_pauses):
        adjacent=previous is not None and tick-previous<=round(1.1e9/fps)
        if frame is not None:
            if current is not None and key==tuple(current['key']) and adjacent:
                current['last_bag_ns']=tick;current['frames']+=1
            else:
                if current is not None:windows.append(current)
                current={'first_bag_ns':tick,'last_bag_ns':tick,'frames':1,'key':list(key)}
        else:
            excluded[reason]+=1
            if current is not None:windows.append(current);current=None
        previous=tick
    if current is not None:windows.append(current)
    return {'windows':[w for w in windows if w['frames']>=min_frames],
            'short_windows':[w for w in windows if w['frames']<min_frames],
            'excluded_grid_frames':dict(excluded),'fps':fps,'max_age_s':max_age,
            'min_frames':min_frames,'pause_policy':'include' if include_pauses else 'exclude','selector_version':2,'recorded_policies':list(policies.values()),'selection':('confirmed human VR epoch; active motion or fresh released idle pause; no cross-source labels'
                         if include_pauses else 'confirmed active human VR motion only; no cross-source labels')}


def export(args):
    metadata=json.loads((args.path/'episode.json').read_text())
    if metadata.get('collection_mode')!='dagger':
        raise ValueError('not a marked DAgger attempt; ordinary bags use bag_dataset.py')
    if not args.inspect and (not metadata.get('finished_unix_ns')
            or type(metadata.get('recorder_exit_code')) is not int
            or metadata['recorder_exit_code'] not in (0,130) or metadata.get('forced_shutdown')):
        raise ValueError('attempt must be cleanly finalized before export; use --inspect to audit partial recordings')
    include_pauses=getattr(args,'pause_policy','include')=='include'
    report=inspect(args.path,args.fps,args.max_age,args.min_frames,include_pauses)
    if args.inspect:
        print(json.dumps(report,indent=2));return report
    if args.root is None:raise ValueError('--root is required for export')
    if args.root.exists():raise ValueError('output root exists; choose a new --root')
    if not report['windows']:raise ValueError('no contiguous expert windows meet minimum length: '+json.dumps(report))
    base.require_output_space(args.root)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    args.root.mkdir(parents=True)
    report.update(source_bag=str(base.bag_path(args.path).resolve()),outputs=[],complete=False)
    manifest=args.root/'dagger_export.json'
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    samples=iter(expert_samples(args.path,args.fps,args.max_age,include_pauses));pending=None
    def rows(window):
        nonlocal pending
        while True:
            item=pending if pending is not None else next(samples,None);pending=None
            if item is None:return
            tick,frame,reason,key=item
            if tick<window['first_bag_ns']:continue
            if tick>window['last_bag_ns']:pending=item;return
            if frame is None or list(key)!=window['key']:
                raise ValueError('source changed between audit and export')
            yield tick,frame,None
    for number,window in enumerate(report['windows'],1):
        root=args.root/f'demo{number}';dataset=None;feedback=[];count=0
        for tick,frame,_ in actual_action_rows(rows(window),offset=1):
            if dataset is None:
                features={'action':{'dtype':'float32','shape':(10,),'names':base.ACTION_NAMES},
                          'observation.state':{'dtype':'float32','shape':(16,),'names':base.STATE_NAMES+['gripper_actual']}}
                for key in ('observation.images.wrist','observation.images.external'):
                    features[key]={'dtype':'image' if args.images else 'video','shape':frame[key].shape,'names':['height','width','channels']}
                dataset=LeRobotDataset.create(repo_id='local/ur3-demo',root=root,fps=args.fps,
                    robot_type='ur3_robotiq',features=features,use_videos=not args.images,
                    rgb_encoder=None if args.images else RGBEncoderConfig(vcodec='h264',crf=18,preset='fast'),encoder_threads=2)
            if count%args.fps==0:base.require_output_space(root)
            feedback.append({'frame_index':count,'bag_ns':tick,**frame['_gripper_feedback']})
            dataset.add_frame({**{key:frame[key] for key in features},'task':metadata['task']});count+=1
        assert count==window['frames']
        dataset.save_episode(parallel_encoding=False);dataset.finalize()
        provenance={'source_bag':str(base.bag_path(args.path).resolve()),'collection_mode':'dagger_correction',
                    'frame':'base','fps':args.fps,'max_age_s':args.max_age,'state_schema':'ur3_tcp_gripper_v3',
                    'action_source':'actual_next','action_offset_frames':1,'action_offset_s':1/args.fps,
                    'rotation6d':'R[:,0] followed by R[:,1]','quaternion_order':'xyzw',
                    'include_command_rejections':False,'quality':{'invalid_after_start':{},'conversion_ready':True,
                    'valid_grid_frames':count,'episode_count':1},'segments':[window],
                    'intervention':{'session':window['key'][0],'id':window['key'][1],'epoch':window['key'][2]},
                    'selection':report['selection'],'selector_version':2,'pause_policy':report['pause_policy'],'recorded_policies':report['recorded_policies'],'tail':'last measured pose held; never crosses correction boundary',
                    'gripper_alignment':'held requested command at observation t; measured gripper is state only'}
        (root/'capture_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        (root/'gripper_feedback.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in feedback))
        report['outputs'].append({'root':str(root.resolve()),'frames':count,'window':window})
        manifest.write_text(json.dumps(report,indent=2)+'\n')
    report['complete']=True;manifest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('path',type=Path)
    p.add_argument('--root',type=Path);p.add_argument('--inspect',action='store_true')
    p.add_argument('--fps',type=int,default=30);p.add_argument('--max-age',type=float,default=.15)
    p.add_argument('--pause-policy',choices=['include','exclude'],default='include')
    p.add_argument('--min-frames',type=int,default=16);p.add_argument('--images',action='store_true')
    a=p.parse_args()
    if a.fps!=30 or not 0<a.max_age<=.15 or a.min_frames<2:
        p.error('30 Hz required; 0 < max-age <= 0.15; min-frames >= 2')
    export(a)

if __name__=='__main__':main()
