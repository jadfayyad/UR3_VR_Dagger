from pathlib import Path
import sys,tempfile,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bag_dataset as m
from actual_tcp_actions import actual_action_rows
from synthetic_capture import make_bag,options


class MeasuredValidationTests(unittest.TestCase):
    def test_auxiliary_topics_do_not_determine_measured_labels(self):
        for mode in ('delayed_active','lost_clutch','stale_target','pause_jitter_no_evidence','rtde_stuck_idle'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                p=Path(directory);make_bag(p,mode);args=options(p)
                self.assertFalse(m.quality(args)['conversion_ready'])
                args.action_source='actual_next'
                report=m.quality(args)
                self.assertTrue(report['conversion_ready'],report)
                self.assertEqual(report['valid_grid_frames'],120)
                rows=list(actual_action_rows(m.frames(p,30,.15,action_source='actual_next')))
                actions=np.stack([frame['action'] for _,frame,_ in rows]);states=np.stack([frame['observation.state'] for _,frame,_ in rows])
                np.testing.assert_array_equal(actions[:-1,:9],states[1:,6:15])

    def test_required_sensor_faults_are_still_rejected(self):
        for mode in ('camera_gap','unknown_start','invalid_gripper_feedback','other_robot_fault','command_rejection'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                p=Path(directory);make_bag(p,mode);args=options(p);args.action_source='actual_next'
                if mode=='invalid_gripper_feedback':args.include_gripper_state=True
                self.assertFalse(m.quality(args)['conversion_ready'])


if __name__=='__main__':unittest.main()
