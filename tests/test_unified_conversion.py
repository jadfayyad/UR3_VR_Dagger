import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pyarrow.parquet as pq
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from synthetic_capture import make_bag, BASE_NS
import bag_dataset as base
import export_dagger as dagger
import convert_dataset as unified


def paused_bag(parent, schema=1, gap=False):
    raw = parent/'ordinary'; raw.mkdir(); make_bag(raw, 'measured_gripper')
    root = parent/'mixed'; root.mkdir()
    metadata = json.loads((raw/'episode.json').read_text())
    metadata.update(collection_mode='dagger', recorder_exit_code=0, finished_unix_ns=BASE_NS+4_000_000_000)
    (root/'episode.json').write_text(json.dumps(metadata))
    store=get_typestore(Stores.ROS2_HUMBLE); kind='std_msgs/msg/String'; String=store.types[kind]
    records=[]
    with AnyReader([raw/'bag'],default_typestore=store) as reader, Writer(root/'bag',version=9) as writer:
        connections={c.id:writer.add_connection(c.topic,c.msgtype,typestore=store) for c in reader.connections}
        for c,t,payload in reader.messages():
            i=round((t-BASE_NS)*30/1e9)
            # Closing while moving; opening at frame 50 while Trigger is released.
            if c.topic==base.GRIPPER_GOAL:
                d=json.loads(reader.deserialize(payload,c.msgtype).data)
                d.update(g=1. if i<50 else 0., known=True)
                payload=store.serialize_cdr(String(json.dumps(d)),kind)
            if gap and c.topic==base.EXTERNAL and i==52: continue
            records.append((t,connections[c.id],payload))
        d=writer.add_connection(dagger.DAGGER,kind,typestore=store)
        control=writer.add_connection(dagger.CONTROL,kind,typestore=store)
        for i in range(120):
            t=BASE_NS+round(i*1e9/30); human=15<=i<=90
            motion=human and (11<=i<40 or 71<=i<100); pause=human and (40<=i<70)
            status=dict(schema=schema,session='fixture',phase='human' if human else 'policy',
                        mode='VR' if human else 'POLICY',epoch=2 if human else 3,expected_epoch=2 if human else 3,
                        expert=(motion or pause) if schema==2 else motion,execute=True,intervention_id=1,stamp_ns=t)
            if schema==2:status.update(expert_motion=motion,expert_pause=pause)
            c=dict(mode='VR' if human else 'POLICY',epoch=status['epoch'],stamp_ns=t)
            records.extend([(t,d,store.serialize_cdr(String(json.dumps(status)),kind)),
                            (t,control,store.serialize_cdr(String(json.dumps(c)),kind))])
        for t,c,payload in sorted(records,key=lambda r:r[0]): writer.write(c,t,payload)
    return root


class UnifiedTests(unittest.TestCase):
    def test_auto_selection_never_calls_policy_an_expert(self):
        blank=dict(collection_mode=None,modes=[],has_dagger=False,has_policy=False)
        with self.assertRaisesRegex(ValueError,'Unknown'):unified.resolve_selection(blank,'auto')
        self.assertEqual(unified.resolve_selection(blank,'demonstration'),'demonstration')
        for mode in ['POLICY','UNKNOWN']:
            with self.assertRaises(ValueError):unified.resolve_selection({**blank,'modes':[mode]},'demonstration')
        with self.assertRaises(ValueError):unified.resolve_selection({**blank,'has_policy':True},'demonstration')
        self.assertEqual(unified.resolve_selection({**blank,'modes':['STOP','VR']},'auto'),'demonstration')
        self.assertEqual(unified.resolve_selection({**blank,'collection_mode':'dagger','has_dagger':True},'auto'),'corrections')
        with self.assertRaises(ValueError):unified.resolve_selection({**blank,'collection_mode':'dagger','has_dagger':True},'demonstration')

    def test_opening_in_pause_survives_and_labels_never_cross_policy(self):
        for schema in (1,2):
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as tmp:
                parent=Path(tmp); source=paused_bag(parent,schema)
                args=argparse.Namespace(path=source,root=parent/'out',inspect=False,fps=30,max_age=.15,
                                        min_frames=4,images=True,pause_policy='include')
                with contextlib.redirect_stdout(io.StringIO()):report=dagger.export(args)
                self.assertEqual(len(report['outputs']),2)  # arming frame 70 splits, never interpolate it
                arrays=[]
                for item in report['outputs']:
                    df=pq.read_table(next((Path(item['root'])/'data').rglob('*.parquet'))).to_pandas()
                    state=np.stack(df['observation.state']);action=np.stack(df['action'])
                    frames=np.rint((state[:,6]-.1)*1000).astype(int)
                    self.assertTrue(all(15<=i<=90 and i!=70 for i in frames))
                    np.testing.assert_array_equal(action[:-1,:9],state[1:,6:15])
                    np.testing.assert_array_equal(action[-1,:9],state[-1,6:15])
                    arrays.append(action[:,-1])
                self.assertTrue(any(((a[:-1]>=.5)&(a[1:]<=.3)).any() for a in arrays))
                old=dagger.inspect(source,30,.15,4,include_pauses=False)
                self.assertLess(sum(w['frames'] for w in old['windows']),sum(w['frames'] for w in report['windows']))

    def test_pause_is_not_accepted_with_missing_motion_flags_fault_or_stale_source(self):
        from test_dagger_state import StateTests
        test=StateTests(); t,latest=test.latest()
        for topic in (base.ACTIVE,base.SERVO_ACTIVE,base.CLUTCH):latest[topic]=(t,False)
        latest[base.STATUS]=(t,'IDLE');latest[dagger.DAGGER][1]['expert']=False
        self.assertIsNotNone(dagger.expert_key(latest,t,150_000_000,allow_pause=True)[0])
        for topic,value in [(base.ACTIVE,True),(base.SERVO_ACTIVE,True),(base.CLUTCH,True),(base.STATUS,'SERVO_HALT')]:
            changed=dict(latest);changed[topic]=(t,value)
            self.assertIsNone(dagger.expert_key(changed,t,150_000_000,allow_pause=True)[0])
        missing=dict(latest);missing.pop(base.CLUTCH)
        self.assertIsNone(dagger.expert_key(missing,t,150_000_000,allow_pause=True)[0])
        self.assertIsNone(dagger.expert_key(latest,t+151_000_000,150_000_000,allow_pause=True)[0])
        latest[dagger.DAGGER][1].update(schema=2,expert_pause=False)
        self.assertIsNone(dagger.expert_key(latest,t,150_000_000,allow_pause=True)[0])

    def test_unified_conversion_refuses_mixed_as_demonstration_and_output_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);source=paused_bag(parent)
            args=argparse.Namespace(path=source,root=parent/'out',inspect=False,selection='demonstration',
                                    pause_policy='include',max_age=.15,min_frames=4,images=True)
            with self.assertRaises(ValueError):unified.convert(args)
            self.assertFalse(args.root.exists())
            args.selection='auto'
            with contextlib.redirect_stdout(io.StringIO()):unified.convert(args)
            self.assertTrue((args.root/'conversion_selection.json').exists())
            with self.assertRaisesRegex(ValueError,'output exists'):unified.convert(args)

    def test_ordinary_conversion_and_batch_resume_do_not_change_old_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);bags=parent/'bags';bags.mkdir();source=bags/'demo1';source.mkdir()
            make_bag(source,'measured_gripper')
            metadata=json.loads((source/'episode.json').read_text())
            metadata.update(collection_mode='demonstration', finished_unix_ns=BASE_NS+4_000_000_000, recorder_exit_code=0)
            (source/'episode.json').write_text(json.dumps(metadata))
            args=argparse.Namespace(path=bags,root=parent/'converted',selection='auto',
                                    pause_policy='include',max_age=.15,min_frames=4,images=True)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(unified.batch(args),0)
                self.assertEqual(unified.batch(args),0)
            report=json.loads((args.root/'_batch_report.json').read_text())
            self.assertEqual(report['counts'],{'skipped':1})
            p=args.root/'demo1';self.assertTrue((p/'meta/info.json').exists())
            self.assertFalse((p/'dagger_export.json').exists())
            args.max_age=.14
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(unified.batch(args),1)

    def test_new_tagged_demonstration_requires_clean_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);source=parent/'raw';source.mkdir();make_bag(source,'measured_gripper')
            meta=json.loads((source/'episode.json').read_text());meta['collection_mode']='demonstration'
            (source/'episode.json').write_text(json.dumps(meta))
            args=argparse.Namespace(path=source,root=parent/'out',inspect=False,selection='auto',
                                    pause_policy='include',max_age=.15,min_frames=4,images=True)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,'cleanly finalized'):
                unified.convert(args)
            self.assertFalse(args.root.exists())


if __name__=='__main__':unittest.main()
