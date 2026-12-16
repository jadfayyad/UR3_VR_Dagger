"""Shell routing checks with a fake Docker executable; no daemon or hardware."""
import json,os
from pathlib import Path
import shutil,subprocess,tempfile,unittest

class ButtonSelectionTests(unittest.TestCase):
    def command(self,mode,running=''):
        with tempfile.TemporaryDirectory(prefix='button-routing-') as tmp:
            root=Path(tmp);(root/'scripts').mkdir();(root/'bin').mkdir()
            shutil.copy2(Path(__file__).resolve().parents[1]/'scripts/capture.sh',root/'scripts/capture.sh')
            stub=root/'bin/docker';stub.write_text('''#!/usr/bin/env python3
import json,os,sys
args=sys.argv[1:]
with open(os.environ['TEST_LOG'],'a') as f:f.write(json.dumps(args)+'\\n')
if args[0]=='inspect':print('["ROS_DOMAIN_ID=77","ROS_LOCALHOST_ONLY=0"]')
elif 'ps' in args and '--quiet' in args and args[-1]==os.environ.get('TEST_RUNNING'):print('running-id')
''');stub.chmod(0o755);log=root/'docker.jsonl'
            env={**os.environ,'PATH':str(root/'bin')+os.pathsep+os.environ['PATH'],'TEST_LOG':str(log),'TEST_RUNNING':running}
            proc=subprocess.run(['bash',str(root/'scripts/capture.sh'),mode],capture_output=True,text=True,env=env)
            calls=[json.loads(v) for v in log.read_text().splitlines()]
            return proc,calls
    def test_dagger_buttons_start_only_recorder_without_camera_restart(self):
        proc,calls=self.command('dagger-buttons');self.assertEqual(proc.returncode,0,proc.stderr)
        up=next(c for c in calls if 'up' in c);self.assertIn('--no-deps',up);self.assertEqual(up[-1],'dagger_button_recorder')
    def test_either_button_service_blocks_the_other_without_stopping_it(self):
        for mode,other in [('buttons','dagger_button_recorder'),('dagger-buttons','button_recorder')]:
            with self.subTest(mode=mode):
                proc,calls=self.command(mode,other);self.assertEqual(proc.returncode,1);self.assertIn('already handled',proc.stderr)
                self.assertFalse(any('up' in c or 'stop' in c for c in calls))
    def test_ordinary_buttons_keep_original_service(self):
        proc,calls=self.command('buttons');self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(next(c for c in calls if 'up' in c)[-1],'button_recorder')

if __name__=='__main__':unittest.main()
