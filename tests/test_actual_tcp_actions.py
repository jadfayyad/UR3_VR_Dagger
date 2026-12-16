import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from actual_tcp_actions import relabel_action_array,actual_action_rows


class ActualActionTests(unittest.TestCase):
    def data(self,n=5):
        states=np.zeros((n,15),dtype=np.float32)
        states[:,6]=np.arange(n)*.01
        states[:,8]=.2
        states[:,9]=states[:,13]=1.
        actions=np.ones((n,10),dtype=np.float32)*.9
        actions[:,9]=np.arange(n)/10
        return states,actions

    def test_next_pose_current_gripper_and_tail_hold(self):
        states,actions=self.data()
        original=actions.copy()
        result=relabel_action_array(states,actions)
        np.testing.assert_array_equal(result[:,:9],states[[1,2,3,4,4],6:15])
        np.testing.assert_array_equal(result[:,9],actions[:,9])
        np.testing.assert_array_equal(actions,original)

    def test_stream_matches_array_and_keeps_current_observation(self):
        states,actions=self.data()
        for offset in (1,2,9):
            rows=[(i,{'observation.state':s,'action':a,'image_sentinel':i},None) for i,(s,a) in enumerate(zip(states,actions))]
            result=list(actual_action_rows(iter(rows),offset))
            np.testing.assert_array_equal(np.stack([f['action'] for _,f,_ in result]),relabel_action_array(states,actions,offset))
            for i,(t,frame,_) in enumerate(result):
                self.assertEqual(t,i);self.assertEqual(frame['image_sentinel'],i)
                np.testing.assert_array_equal(frame['observation.state'],states[i])

    def test_missing_future_is_never_silently_joined(self):
        states,actions=self.data()
        rows=[(0,{'observation.state':states[0],'action':actions[0]},None),(1,None,'camera missing'),
              (2,{'observation.state':states[2],'action':actions[2]},None)]
        with self.assertRaises(ValueError):list(actual_action_rows(rows))

    def test_episodes_are_labeled_separately(self):
        first,actions=self.data(3);second,_=self.data(3);second[:,6]+=1
        a=relabel_action_array(first,actions);b=relabel_action_array(second,actions)
        self.assertAlmostEqual(float(a[-1,0]),.02)
        self.assertAlmostEqual(float(b[0,0]),1.01)

    def test_offset_and_shapes_are_validated(self):
        states,actions=self.data()
        for offset in (0,-1,True):
            with self.assertRaises(ValueError):relabel_action_array(states,actions,offset)
        with self.assertRaises(ValueError):relabel_action_array(states[:,:14],actions)


if __name__=='__main__':unittest.main()
