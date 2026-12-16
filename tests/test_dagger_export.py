from argparse import Namespace
import json
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
import pyarrow.parquet as pq
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores,get_typestore
from synthetic_capture import make_bag,BASE_NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bag_dataset as base
import export_dagger as dagger


def mixed_bag(parent):
    original=parent/'ordinary';original.mkdir();make_bag(original,'measured_gripper')
    result=parent/'mixed';result.mkdir();metadata=json.loads((original/'episode.json').read_text());metadata.update(collection_mode='dagger',finished_unix_ns=BASE_NS+4_000_000_000,recorder_exit_code=0);(result/'episode.json').write_text(json.dumps(metadata))
    store=get_typestore(Stores.ROS2_HUMBLE);kind='std_msgs/msg/String';String=store.types[kind];records=[]
    with AnyReader([original/'bag'],default_typestore=store) as reader,Writer(result/'bag',version=9) as writer:
        conns={c.id:writer.add_connection(c.topic,c.msgtype,typestore=store) for c in reader.connections}
        for c,t,raw in reader.messages():
            i=round((t-BASE_NS)*30/1e9)
            if c.topic==base.STATUS and i==75:raw=store.serialize_cdr(String('SERVO_HALT_RELEASE_TO_REARM: status=2'),kind)
            records.append((t,conns[c.id],raw))
        d=writer.add_connection(dagger.DAGGER,kind,typestore=store);c=writer.add_connection(dagger.CONTROL,kind,typestore=store)
        for i in range(120):
            t=BASE_NS+round(i*1e9/30);human=15<=i<=35 or 65<=i<=85;epoch=2 if i<50 else 4;identity=1 if i<50 else 2
            status={'schema':1,'session':'fixture','phase':'human' if human else 'policy','mode':'VR' if human else 'POLICY','epoch':epoch,'expected_epoch':epoch,'expert':human,'execute':True,'intervention_id':identity,'stamp_ns':t}
            control={'mode':'VR' if human and i!=25 else 'POLICY','epoch':epoch,'stamp_ns':t}
            records.extend([(t,d,store.serialize_cdr(String(json.dumps(status)),kind)),(t,c,store.serialize_cdr(String(json.dumps(control)),kind))])
        for t,c,raw in sorted(records,key=lambda x:x[0]):writer.write(c,t,raw)
    return result


class ExportTests(unittest.TestCase):
    def test_only_human_frames_no_labels_across_policy_fault_or_clutch_boundary(self):
        with tempfile.TemporaryDirectory(prefix='dagger-export-') as tmp:
            parent=Path(tmp);source=mixed_bag(parent);root=parent/'corrections';args=Namespace(path=source,root=root,inspect=False,fps=30,max_age=.15,min_frames=4,images=True,pause_policy='exclude')
            report=dagger.export(args)
            self.assertTrue(report['complete']);self.assertEqual(len(report['outputs']),4)
            for output in report['outputs']:
                p=Path(output['root']);table=pq.read_table(next((p/'data').rglob('*.parquet'))).to_pandas();state=np.stack(table['observation.state']);action=np.stack(table.action)
                future=np.minimum(np.arange(len(state))+1,len(state)-1);np.testing.assert_array_equal(action[:,:9],state[future,6:15])
                source_frames=np.rint((state[:,6]-.1)*1000).astype(int)
                self.assertTrue(all((15<=i<=35 and i!=25) or (65<=i<=85 and i!=75) for i in source_frames))
                self.assertEqual(state.shape[1],16);self.assertEqual(action.shape[1],10)
                self.assertTrue((p/'gripper_feedback.jsonl').exists())
                prov=json.loads((p/'capture_provenance.json').read_text());self.assertEqual(prov['collection_mode'],'dagger_correction')
            with self.assertRaisesRegex(ValueError,'output root exists'):dagger.export(args)
            with self.assertRaisesRegex(ValueError,'Mixed DAgger bag'):base.convert(Namespace(path=source))
    def test_inspect_and_no_expert_do_not_create_output(self):
        with tempfile.TemporaryDirectory(prefix='dagger-inspect-') as tmp:
            parent=Path(tmp);source=mixed_bag(parent);root=parent/'not-created';args=Namespace(path=source,root=root,inspect=True,fps=30,max_age=.15,min_frames=4,images=True,pause_policy='exclude')
            dagger.export(args);self.assertFalse(root.exists())
            args.inspect=False;args.min_frames=10000
            with self.assertRaisesRegex(ValueError,'no contiguous expert'):dagger.export(args)
            self.assertFalse(root.exists())
            args.min_frames=4
            metadata=source/'episode.json';v=json.loads(metadata.read_text());v.pop('finished_unix_ns');metadata.write_text(json.dumps(v))
            with self.assertRaisesRegex(ValueError,'cleanly finalized'):dagger.export(args)
            self.assertFalse(root.exists())

if __name__=='__main__':unittest.main()
