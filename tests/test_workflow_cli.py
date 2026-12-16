"""Exercise the real workflow shell against fake services, never Docker/hardware."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'scripts').mkdir();(self.root/'config').mkdir()
        source=Path(__file__).resolve().parents[1]/'scripts/workflow.sh'
        shutil.copy2(source,self.root/'scripts/workflow.sh')
        for name in ['capture.sh','dagger_rollout.sh','run.sh','train_gripper_v3.sh']:
            (self.root/'scripts'/name).write_text('#!/bin/bash\nprintf "%s\\n" "'+name+'" "$@"\n')
        (self.root/'config/workflow.env').write_text('GRIPPER_OPEN_THRESHOLD=0.3\nGRIPPER_CLOSE_THRESHOLD=0.5\nPOLICY_GRIPPER_MODE=hysteresis\n')
        model=self.root/'model';model.mkdir();(model/'config.json').write_text('{}')
        self.env={**os.environ,'TELEOP_ROOT':str(self.root),'POLICY_PATH':str(model)}
        for k in ['GRIPPER_OPEN_THRESHOLD','GRIPPER_CLOSE_THRESHOLD']:self.env.pop(k,None)

    def run_cli(self,*args,**env):
        return subprocess.run(['bash',str(self.root/'scripts/workflow.sh'),*args],env={**self.env,**env},capture_output=True,text=True)

    def test_same_runner_explicit_execution_and_threshold_precedence(self):
        for command in ['policy','dagger']:
            result=self.run_cli(command,'--execute','--gripper-open-threshold=0.4')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('dagger-bridge',result.stdout)
            self.assertIn('dagger_rollout.sh',result.stdout)
            self.assertLess(result.stdout.index('--gripper-open-threshold=0.3'),result.stdout.index('--gripper-open-threshold=0.4'))
            self.assertIn('--execute',result.stdout)
        result=self.run_cli('policy',GRIPPER_OPEN_THRESHOLD='0.25')
        self.assertIn('--gripper-open-threshold=0.25',result.stdout)
        self.assertNotIn('--execute',result.stdout)

    def test_record_modes_remain_separate_and_invalid_flags_do_not_start_services(self):
        self.assertIn('buttons\n',self.run_cli('record','demonstration').stdout)
        self.assertIn('dagger-buttons-stop',self.run_cli('record','corrections','stop').stdout)
        result=self.run_cli('record','bad');self.assertNotEqual(result.returncode,0)
        self.assertNotIn('capture.sh',result.stdout)
        result=self.run_cli('record','demonstration','start','--bad')
        self.assertNotEqual(result.returncode,0);self.assertNotIn('capture.sh',result.stdout)

    def test_manual_vr_delegates_and_does_not_start_recording(self):
        result=self.run_cli('vr');self.assertEqual(result.returncode,0)
        self.assertEqual(result.stdout.splitlines(),['run.sh','mode','VR'])
        self.assertNotEqual(self.run_cli('vr','--bad').returncode,0)

    def test_no_silent_checkpoint_fallback(self):
        result=self.run_cli('policy',POLICY_PATH='')
        self.assertNotEqual(result.returncode,0);self.assertNotIn('capture.sh',result.stdout)


if __name__=='__main__':unittest.main()
