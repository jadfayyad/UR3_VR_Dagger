from pathlib import Path
import subprocess,sys,tempfile,threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from recording_guard import acquire_recording_lease,watch_disk


class GuardTests(unittest.TestCase):
    def test_manual_and_button_recordings_share_one_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            lease=acquire_recording_lease(directory,0)
            try:
                with self.assertRaisesRegex(ValueError,'already writing'):acquire_recording_lease(directory,0)
            finally:lease.close()
            acquire_recording_lease(directory,0).close()

    def test_rosbag_child_retains_lease_if_parent_disappears(self):
        with tempfile.TemporaryDirectory() as directory:
            lease=acquire_recording_lease(directory,0)
            child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(.3)'],pass_fds=(lease.fileno(),))
            lease.close()
            try:
                with self.assertRaisesRegex(ValueError,'already writing'):acquire_recording_lease(directory,0)
            finally:child.wait()
            acquire_recording_lease(directory,0).close()

    def test_insufficient_disk_releases_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('recording_guard.shutil.disk_usage',return_value=SimpleNamespace(free=1)):
                with self.assertRaisesRegex(ValueError,'Insufficient disk'):acquire_recording_lease(directory,100)
            acquire_recording_lease(directory,0).close()

    def test_disk_guard_requests_clean_stop_without_robot_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            child=SimpleNamespace(poll=lambda:None,wait=lambda timeout:0)
            recording=SimpleNamespace(child=child,output=Path(directory)/'demo1',metadata={},stopped=False)
            def stop():recording.stopped=True
            recording.request_stop=stop
            with patch('recording_guard.shutil.disk_usage',return_value=SimpleNamespace(free=1)):
                watch_disk(recording,100,threading.Event(),.01)
            self.assertTrue(recording.stopped)
            self.assertEqual(recording.metadata['stop_reason'],'low_disk_space')


if __name__=='__main__':unittest.main()
