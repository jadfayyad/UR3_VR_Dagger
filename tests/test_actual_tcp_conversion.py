import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pyarrow.parquet as pq
from synthetic_capture import make_bag


class ConversionTests(unittest.TestCase):
    def test_cli_default_matches_next_measured_pose_and_keeps_gripper_time(self):
        project=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='actual-tcp-conversion-') as temporary:
            root=Path(temporary);source=root/'episode';source.mkdir()
            make_bag(source)
            output=root/'actual_next'
            result=subprocess.run([sys.executable,str(project/'scripts/bag_dataset.py'),'convert',str(source),
                                   '--root',str(output),'--repo-id','local/test-actual','--images'],
                                  capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr+result.stdout)
            data=pq.read_table(next((output/'data').rglob('*.parquet')))
            states=np.stack(data['observation.state'].to_pylist());actions=np.stack(data['action'].to_pylist())
            future=np.minimum(np.arange(len(states))+1,len(states)-1)
            np.testing.assert_array_equal(actions[:,:9],states[future,6:15])
            self.assertAlmostEqual(float(actions[44,9]),64/255,places=6)
            self.assertAlmostEqual(float(actions[45,9]),.8,places=6)
            metadata=json.loads((output/'capture_provenance.json').read_text())
            self.assertEqual(metadata['action_source'],'actual_next')
            self.assertEqual(metadata['action_offset_frames'],1)
            self.assertEqual(len(actions),120)


if __name__=='__main__':unittest.main()
