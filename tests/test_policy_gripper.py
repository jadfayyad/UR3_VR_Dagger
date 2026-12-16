"""POLICY-only hysteresis lifecycle checks; RPC mocked, no ROS/hardware."""
import math
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'plugins/lerobot_robot_ur3'))
from lerobot_robot_ur3.gripper import GripperHysteresis
from lerobot_robot_ur3.robot import UR3ROS,UR3ROSConfig
from lerobot_robot_ur3.protocol import ACTION_NAMES

class HysteresisTests(unittest.TestCase):
    def test_no_initial_guess_and_no_pressure_ramp_from_measured_closure(self):
        f=GripperHysteresis()
        with self.assertRaises(ValueError):f.target(.5)
        f.reset(1.)  # Last commanded close; measured fingers may have stopped on ball.
        self.assertEqual([f.target(x) for x in [.3,.5,.69]],[1.,1.,1.])
        f.reset(f.target(.1));self.assertEqual(f.target(.5),0.)
        f.reset(f.target(.8));self.assertEqual(f.target(.36),1.)
        f.reset(.45);self.assertEqual(f.target(.5),.45)  # Preserve partial startup goal.
        for v in [float('nan'),float('inf'),-1,2]:
            with self.assertRaises(ValueError):f.target(v)
        for lo,hi in [(.7,.2),(.2,.2),(-.1,.7),(.2,1.1),(math.nan,.7)]:
            with self.assertRaises(ValueError):GripperHysteresis(lo,hi)

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
    def robot(self,**kw):
        r=UR3ROS(UR3ROSConfig(calibration_dir=Path(self.temp.name),width=1,height=1,warmup_actions=0,**kw));self.addCleanup(r.disconnect);return r
    def observe(self,r,requested=0.,measured=.4,epoch=7):
        state=[0.]*6+[0.,0.,.2,1.,0.,0.,0.,1.,0.]
        if r.config.include_gripper_state:state.append(measured)
        header={'state':state,'shape':[1,1,3],'observation_id':1,'control':{'epoch':epoch},'gripper_feedback':{'valid':True,'requested_norm':requested,'position_norm':measured}}
        r._rpc=Mock(return_value=(header,[bytes(3),bytes(3)]));obs=r.get_observation();r._rpc=Mock(return_value=({'ok':True},[]));return obs
    def action(self,g):return {k+'.pos':v for k,v in zip(ACTION_NAMES,[.1,.2,.3,1.,0.,0.,0.,1.,0.,g])}
    def test_default_continuous_and_cartesian_contract_unchanged(self):
        r=self.robot();self.observe(r);action=self.action(.36);result=r.send_action(action);request=r._rpc.call_args.args[0]
        self.assertEqual(request['action'],list(action.values()));self.assertNotIn('gripper_filter',request);self.assertEqual(result,action)
    def test_filter_changes_only_gripper_reports_raw_and_uses_requested_not_actual(self):
        r=self.robot(gripper_mode='hysteresis',include_gripper_state=True);obs=self.observe(r,requested=1.,measured=.4)
        self.assertEqual(obs['gripper_actual.pos'],.4)
        action=self.action(.36);result=r.send_action(action);request=r._rpc.call_args.args[0]
        self.assertEqual(request['action'][:9],list(action.values())[:9]);self.assertEqual(request['action'][-1],1.);self.assertEqual(result[ACTION_NAMES[-1]+'.pos'],1.);self.assertEqual(action[ACTION_NAMES[-1]+'.pos'],.36);self.assertEqual(request['gripper_filter']['input'],.36)
    def test_rpc_failure_does_not_commit_decision(self):
        r=self.robot(gripper_mode='hysteresis');self.observe(r);r._rpc.side_effect=RuntimeError('rejected')
        with self.assertRaises(RuntimeError):r.send_action(self.action(.9))
        self.assertEqual(r.gripper_filter.state,0.)
    def test_epoch_and_disconnect_clear_old_decisions(self):
        r=self.robot(gripper_mode='hysteresis');self.observe(r);r.send_action(self.action(.9));self.assertEqual(r.gripper_filter.state,1.)
        self.observe(r,requested=0.,epoch=8);self.assertEqual(r.gripper_filter.state,0.);r.disconnect();self.assertIsNone(r.gripper_filter.state)
    def test_warmup_close_never_arms_first_execution_from_intermediate_prediction(self):
        r=self.robot(gripper_mode='hysteresis',dry_run=False);r.warmup=1;self.observe(r,requested=0.);r.send_action(self.action(.9));self.assertFalse(r._rpc.call_args.args[0]['execute']);self.assertEqual(r.gripper_filter.state,1.)
        self.observe(r,requested=0.);middle=(r.config.gripper_open_threshold+r.config.gripper_close_threshold)/2;r.send_action(self.action(middle));request=r._rpc.call_args.args[0];self.assertTrue(request['execute']);self.assertEqual(request['action'][-1],0.)
    def test_missing_feedback_blocks_enabled_filter(self):
        r=self.robot(gripper_mode='hysteresis');self.observe(r);header={'state':[0.]*15,'shape':[1,1,3],'observation_id':1,'gripper_feedback':None};r._rpc=Mock(return_value=(header,[bytes(3),bytes(3)]))
        with self.assertRaises(ValueError):r.get_observation()

if __name__=='__main__':unittest.main()
