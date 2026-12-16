"""Shared exclusion and disk-space guard for manual and B-triggered recordings."""
import fcntl
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading


def minimum_free_bytes():
    value=float(os.getenv('RECORD_MIN_FREE_GB','2'))
    if not math.isfinite(value) or value<=0:raise ValueError('RECORD_MIN_FREE_GB must be positive')
    return int(value*1024**3)


def acquire_recording_lease(root, minimum=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    lease=(root/'.recording.lock').open('a+')
    try:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another manual/B recorder is already writing in this directory; stop that recording first') from exc
        required=minimum_free_bytes() if minimum is None else minimum
        free=shutil.disk_usage(root).free
        if free<required:raise ValueError(f'Insufficient disk space: {free/1024**3:.2f} GiB free, need {required/1024**3:.2f} GiB reserve')
        return lease
    except Exception:
        lease.close();raise


def watch_disk(recording, required, done, interval=.5):
    while not done.is_set() and recording.child.poll() is None:
        free=shutil.disk_usage(recording.output.parent).free
        if free<required:
            recording.metadata.update(stop_reason='low_disk_space',free_bytes_on_stop=free,disk_reserve_bytes=required)
            print(f'DATASET STOP: low disk space ({free/1024**3:.2f} GiB); finalizing bag',flush=True)
            recording.request_stop()
            # Keep enough headroom for metadata even if the recorder does not respond to SIGINT.
            try:recording.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                recording.metadata['forced_shutdown']=True
                try:os.killpg(recording.child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:recording.child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:os.killpg(recording.child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            return
        done.wait(interval)
