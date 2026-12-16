from pathlib import Path
import json,sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bag_dataset as m
from actual_tcp_actions import actual_action_rows
from synthetic_capture import make_bag,options


class RejectionTests(unittest.TestCase):
    def test_rejection_requires_explicit_mode_and_retains_all_measured_frames(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);make_bag(root,'command_rejection')
            args=options(root)
            self.assertFalse(m.quality(args)['conversion_ready'])
            args.include_command_rejections=True
            quality=m.quality(args)
            self.assertTrue(quality['conversion_ready'])
            self.assertEqual(quality['valid_grid_frames'],120)
            self.assertEqual(quality['included_command_rejection_frames'],2)
            rows=list(actual_action_rows(m.frames(root,30,.15,include_command_rejections=True)))
            for i in (20,21):
                self.assertEqual(rows[i][1]['_phase'],'command_rejected')
                self.assertEqual(rows[i][1]['_source_rejection'],m.COMMAND_REJECTION)
                np.testing.assert_array_equal(rows[i][1]['action'][:9],rows[i+1][1]['observation.state'][6:15])

    def test_camera_gaps_and_other_robot_faults_are_never_accepted(self):
        for mode in ('rejection_camera_gap','other_robot_fault'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
                root=Path(d);make_bag(root,mode);args=options(root);args.include_command_rejections=True
                self.assertFalse(m.quality(args)['conversion_ready'])

    def test_low_disk_termination_requires_review(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);make_bag(root)
            p=root/'episode.json';data=json.loads(p.read_text());data['stop_reason']='low_disk_space';p.write_text(json.dumps(data))
            self.assertFalse(m.quality(options(root))['conversion_ready'])


if __name__=='__main__':unittest.main()
