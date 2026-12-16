import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from dagger_state import DaggerState
from export_dagger import expert_key,DAGGER,CONTROL,SOURCE_TOPICS
import bag_dataset as base

class StateTests(unittest.TestCase):
    def test_handover_fault_and_explicit_ack(self):
        s=DaggerState('session',True);s.begin('VR');self.assertEqual(s.phase,'switching');s.confirm('VR',5)
        self.assertFalse(s.status({'mode':'VR','epoch':5},'TRACKING',True,True,False)['expert'])
        self.assertTrue(s.status({'mode':'VR','epoch':5},'TRACKING',True,True,True)['expert'])
        s.observe({'mode':'STOP','epoch':6,'reason':'fault'},'IDLE');self.assertEqual(s.phase,'fault')
        with self.assertRaises(ValueError):s.begin('POLICY')
        s.begin('STOP');s.confirm('STOP',7);s.begin('POLICY');s.confirm('POLICY',8)
        self.assertFalse(s.status({'mode':'POLICY','epoch':8},'TRACKING',True,True,True)['expert'])
        s.observe({'mode':'POLICY','epoch':8},'SERVO_HALT');self.assertEqual(s.phase,'fault')
    def test_preview_never_selects_a_motion_source(self):
        s=DaggerState('preview')
        for mode in ['STOP','VR','POLICY']:
            with self.assertRaises(ValueError):s.begin(mode)
    def latest(self):
        t=1_000_000_000
        d={'schema':1,'stamp_ns':t,'phase':'human','expert':True,'execute':True,'mode':'VR','epoch':3,
           'expected_epoch':3,'session':'a','intervention_id':1}
        c={'stamp_ns':t,'mode':'VR','epoch':3}
        return t,{DAGGER:(t,d),CONTROL:(t,c),base.ACTIVE:(t,True),base.SERVO_ACTIVE:(t,True),base.CLUTCH:(t,True),base.STATUS:(t,'TRACKING')}
    def test_selected_vr_is_not_proof_of_expert_action(self):
        t,v=self.latest();self.assertEqual(expert_key(v,t,150_000_000)[0],('a',1,3))
        for topic,value in [(base.ACTIVE,False),(base.SERVO_ACTIVE,False),(base.CLUTCH,False),(base.STATUS,'IDLE')]:
            with self.subTest(topic=topic):
                _,v=self.latest();v[topic]=(t,value);self.assertIsNone(expert_key(v,t,150_000_000)[0])
        _,v=self.latest();v[CONTROL][1]['epoch']=4;self.assertIsNone(expert_key(v,t,150_000_000)[0])
        _,v=self.latest();self.assertIsNone(expert_key(v,t+151_000_000,150_000_000)[0])
        _,v=self.latest();v[DAGGER][1]['phase']='switching';self.assertIsNone(expert_key(v,t,150_000_000)[0])


class PauseStateTests(unittest.TestCase):
    def test_only_fresh_confirmed_released_vr_is_a_pause(self):
        state=DaggerState('s',True);state.confirm('VR',8)
        control={'mode':'VR','epoch':8}
        self.assertFalse(state.status(control,'IDLE')['expert'])
        status=state.status(control,'IDLE',pause_confirmed=True)
        self.assertTrue(status['expert_pause']);self.assertTrue(status['expert'])
        self.assertFalse(status['expert_motion']);self.assertEqual(status['control_source'],'VR')
        for rtde in ['TRACKING','SERVO_HALT','UNKNOWN']:
            self.assertFalse(state.status(control,rtde,pause_confirmed=True)['expert_pause'])
        state.begin('POLICY')
        self.assertFalse(state.status(control,'IDLE',pause_confirmed=True)['expert'])
        state=DaggerState('preview',False);state.confirm('VR',8)
        self.assertFalse(state.status(control,'IDLE',pause_confirmed=True)['expert'])

if __name__=='__main__':unittest.main()
