import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bag_dataset as m
from gripper_feedback_schema import decode_gripper_state
from synthetic_capture import make_bag,options,BASE_NS
from argparse import Namespace


class GripperDatasetTests(unittest.TestCase):
    def test_measured_state_is_not_command_and_is_not_shifted(self):
        with tempfile.TemporaryDirectory() as parent:
            source=Path(parent)/'bag_source';source.mkdir();make_bag(source,'measured_gripper')
            root=Path(parent)/'v3'
            args=Namespace(path=source,root=root,repo_id='local/test-v3',fps=30,max_age=.15,
                           initial_gripper=None,min_frames=8,task=None,images=True,
                           action_source='actual_next',action_offset_frames=1,include_gripper_state=True)
            self.assertEqual(m.convert(args),0)
            data=pq.read_table(next((root/'data').rglob('*.parquet')))
            state=np.stack(data['observation.state'].to_pylist());action=np.stack(data['action'].to_pylist())
            self.assertEqual(state.shape,(120,16))
            self.assertAlmostEqual(float(state[44,15]),32/255,places=6)
            self.assertAlmostEqual(float(state[45,15]),128/255,places=6)
            self.assertAlmostEqual(float(action[45,9]),.8,places=6)
            np.testing.assert_array_equal(action[:-1,:9],state[1:,6:15])
            log=[json.loads(l) for l in (root/'gripper_feedback.jsonl').read_text().splitlines()]
            self.assertEqual(log[45]['object_status'],2)
            self.assertEqual(log[45]['requested_position'],204)
            info=json.loads((root/'meta/info.json').read_text())
            self.assertEqual(info['features']['observation.state']['names'][-1],'gripper_actual')

    def test_missing_inactive_or_stale_feedback_blocks_v3_but_not_legacy(self):
        for mode in ('normal','missing_gripper_feedback','invalid_gripper_feedback'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as parent:
                source=Path(parent);make_bag(source,mode)
                args=options(source);args.include_gripper_state=True
                self.assertFalse(m.quality(args)['conversion_ready'])
                args.include_gripper_state=False
                self.assertTrue(m.quality(args)['conversion_ready'])

    def test_decoder_rejects_inactive_and_stale(self):
        good={'schema':1,'valid':True,'stamp_ns':BASE_NS,'activation_status':3,
              'object_status':2,'position':128,'position_norm':128/255,'requested_position':255}
        self.assertEqual(decode_gripper_state(good,BASE_NS)['position'],128)
        for change in ({'valid':False},{'activation_status':0},{'stamp_ns':BASE_NS-10**9},
                       {'position_norm':float('nan')},{'position':256}):
            with self.assertRaises(ValueError):decode_gripper_state({**good,**change},BASE_NS)


if __name__=='__main__':unittest.main()
