"""Record raw data only. Never publish commands or change robot parameters."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import time
import threading
from dataclasses import dataclass
from capture_gripper import GRIPPER_GOAL, decode_goal
from recording_guard import acquire_recording_lease, minimum_free_bytes, watch_disk


TOPICS = [
    "/cameras/wrist/image_raw", "/cameras/external/image_raw",
    "/joint_states", "/teleop/tcp_actual", "/teleop/target_pose",
    "/team_1/gripper_command", "/vr/right_hand/active", "/teleop/active",
    "/teleop/servo/active", "/teleop/servo/status", "/teleop/rtde_status",
    "/teleop/pose_status", "/teleop/tracking_status", "/teleop/clock_status",
    "/teleop/servo/joint_trajectory", "/tf", "/tf_static",
    "/teleop/gripper_state", GRIPPER_GOAL, "/teleop/gripper_command", "/teleop/control_mode", "/teleop/control_status",
]

DAGGER_TOPICS = TOPICS + ['/dagger/status', '/policy/command', '/policy/prediction',
                          '/policy/target_status', '/policy/stop', '/vr/target_pose',
                          '/vr/target_active', '/teleop/control/request',
                          '/teleop/control/request_status']

TRAINING_TOPICS = TOPICS[:4] + ["/teleop/active", "/teleop/servo/active",
                               "/teleop/rtde_status", GRIPPER_GOAL]


def preflight(timeout, require_gripper=True):
    """Check live DDS delivery, not the possibly stale ros2 CLI discovery cache."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Bool, String

    kinds = {"/cameras/wrist/image_raw": Image, "/cameras/external/image_raw": Image,
             "/joint_states": JointState, "/teleop/tcp_actual": PoseStamped,
             "/vr/right_hand/active": Bool, "/teleop/active": Bool,
             "/teleop/servo/active": Bool, "/teleop/rtde_status": String, GRIPPER_GOAL: String}
    counts = dict.fromkeys(kinds, 0)
    frames = set()
    goal = {"latest": None}
    rclpy.init()
    node = Node("capture_preflight")
    subscriptions = []
    def callback(topic):
        def received(msg):
            counts[topic] += 1
            if topic == "/teleop/tcp_actual":
                frames.add(msg.header.frame_id)
            if topic == GRIPPER_GOAL:
                try:
                    goal["latest"] = decode_goal(msg.data)
                except ValueError:
                    goal["latest"] = None
        return received
    try:
        for topic, kind in kinds.items():
            subscriptions.append(node.create_subscription(kind, topic, callback(topic), qos_profile_sensor_data))
        deadline = time.monotonic() + timeout
        if require_gripper:
            print("Waiting for live data and known gripper goal. After restarting cameras, change Grip once "
                  "with Trigger released; the observer remembers it across subsequent recordings.", flush=True)
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
            if (all(count >= 2 for topic, count in counts.items() if topic != "/vr/right_hand/active")
                    and (not require_gripper or goal["latest"] is not None)
                    and all(node.get_publishers_info_by_topic(topic)
                            for topic in ("/teleop/target_pose",))):
                break
        missing_samples = [topic for topic, count in counts.items()
                           if count < 2 and topic != "/vr/right_hand/active"]
        # Target and grip are event-driven; do not require motion to pass preflight.
        missing_publishers = [topic for topic in ("/teleop/target_pose",)
                              if not node.get_publishers_info_by_topic(topic)]
        print("Preflight live messages: " + json.dumps(counts), flush=True)
        if missing_samples or missing_publishers:
            raise ValueError("No live data on: " + ", ".join(missing_samples)
                             + "; missing command publishers: " + ", ".join(missing_publishers)
                             + ". Check ROS domain/localhost and DDS transport. Topic discovery alone is insufficient.")
        if frames != {"base"}:
            raise ValueError("TCP frame must be base; observed: " + repr(frames))
        if require_gripper and goal["latest"] is None:
            raise ValueError("Initial gripper goal is unknown. Change Grip once with Trigger released, then retry. "
                             "No bag was started; no default-open value is assumed.")
        return goal["latest"]
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def message_counts(bag):
    counts = {}
    for db_path in bag.glob("*.db3"):
        with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            for topic, count in db.execute("SELECT topics.name, COUNT(messages.id) FROM topics "
                                          "LEFT JOIN messages ON messages.topic_id=topics.id GROUP BY topics.id"):
                counts[topic] = counts.get(topic, 0) + count
    return counts


@dataclass
class Recording:
    output: Path
    metadata: dict
    child: subprocess.Popen
    lease: object = None
    guard_done: object = None
    guard_thread: object = None

    def request_stop(self):
        if self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass


def start_recording(output, task, initial_goal, *, reserved=False, capture_output=False, extra=None, topics=None):
    """Start rosbag directly; callers perform live readiness checks BEFORE the trigger."""
    required=minimum_free_bytes()
    lease=acquire_recording_lease(output.parent,required)
    try:
        if not reserved:
            output.mkdir(parents=True, exist_ok=False)
    except Exception:
        lease.close();raise
    selected_topics = TOPICS if topics is None else topics
    metadata = {"task": task, "started_unix_ns": time.time_ns(), "topics": selected_topics,
                "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                "ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY"),
                "dds_profile": os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE"),
                "initial_gripper_goal": initial_goal,
                "episode_policy": "one bag = one episode, pauses and clutch reanchors included; end on operator stop",
                "action": "xyz_m + rotation6d_columns + gripper_closure_0_1",
                "frame": "base", "quaternion_order": "xyzw",
                "camera_timestamp": "ROS host time after V4L2 read, not hardware exposure time",
                **(extra or {})}
    metadata['disk_reserve_bytes']=required
    try:
        (output / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
    except Exception:
        lease.close();raise
    kwargs = {"start_new_session": True, "pass_fds": (lease.fileno(),)}
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        child = subprocess.Popen(["ros2", "bag", "record", "-s", "sqlite3", "-o", str(output / "bag"), *selected_topics], **kwargs)
    except Exception as exc:
        lease.close()
        metadata.update(start_error=str(exc), finished_unix_ns=time.time_ns())
        (output / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
        raise
    recording=Recording(output,metadata,child,lease,threading.Event())
    recording.guard_thread=threading.Thread(target=watch_disk,args=(recording,required,recording.guard_done),daemon=True)
    recording.guard_thread.start()
    return recording


def _finish_recording(recording, timeout=None):
    """Drain rosbag and store counts; never signal robot or gripper topics."""
    try:
        code = recording.child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        recording.metadata["forced_shutdown"] = True
        os.killpg(recording.child.pid, signal.SIGTERM)
        try:
            code = recording.child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(recording.child.pid, signal.SIGKILL)
            code = recording.child.wait()
    if recording.guard_done is not None:
        recording.guard_done.set()
        recording.guard_thread.join(timeout=1)
    counts = message_counts(recording.output / "bag")
    missing = [topic for topic in TRAINING_TOPICS if counts.get(topic, 0) == 0]
    recording.metadata.update(finished_unix_ns=time.time_ns(), recorder_exit_code=code,
                              message_counts=counts, missing_training_data=missing)
    (recording.output / "episode.json").write_text(json.dumps(recording.metadata, indent=2) + "\n")
    print("Recorded messages: " + json.dumps(counts, indent=2), flush=True)
    if missing:
        print("INCOMPLETE demonstration: no messages on " + ", ".join(missing), flush=True)
    if (missing or recording.metadata.get("forced_shutdown") or recording.metadata.get("stop_reason")=="low_disk_space") and code == 0:
        return 2
    return code if code >= 0 else 128 - code


def finish_recording(recording, timeout=None):
    try:
        return _finish_recording(recording, timeout)
    finally:
        if recording.guard_done is not None:
            recording.guard_done.set()
            recording.guard_thread.join(timeout=1)
        if recording.lease is not None:
            recording.lease.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="Unique episode directory name")
    parser.add_argument("--dagger", action="store_true", help="Record a mixed DAgger attempt with source provenance")
    parser.add_argument("--task")
    parser.add_argument("--output-root", type=Path, default=Path("/data/bags_clean_table"))
    parser.add_argument("--check-only", action="store_true", help="Check live messages without writing a bag")
    parser.add_argument("--preflight-timeout", type=float, default=30.)
    args = parser.parse_args()
    if not 0 < args.preflight_timeout <= 60:
        parser.error("preflight-timeout must be in (0, 60]")
    if not args.check_only and (not args.name or not args.task):
        parser.error("--name and --task are required for recording")
    try:
        # Recording must not wait for the operator to grasp. An unknown initial
        # goal is reported explicitly during conversion, never silently trimmed.
        initial_goal = preflight(args.preflight_timeout, require_gripper=False)
    except ValueError as exc:
        parser.error(str(exc))
    if args.check_only:
        print("PASS: cameras and robot feedback are arriving. Gripper goal: "
              + (str(initial_goal["g"]) if initial_goal is not None else "UNKNOWN; change Grip once before first recording"))
        return 0
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        parser.error("name must contain only letters, digits, _, - and .")
    output = args.output_root / args.name
    initial_text = f"{initial_goal['g']:.3f}" if initial_goal is not None else "UNKNOWN"
    print(f"Starting one episode now; initial gripper goal={initial_text}. "
          "Wait for rosbag subscriptions, then demonstrate. Trigger releases and pauses stay in this episode. "
          "Ctrl+C ends it.", flush=True)
    if initial_goal is None:
        print("The bag starts now without waiting for Grip. Conversion needs an independently known "
              "initial-gripper value; it will not crop the beginning or assume open.", flush=True)
    # An isolated process group lets us request a clean rosbag shutdown on Ctrl+C or Docker stop.
    recording = start_recording(output, args.task, initial_goal,
        topics=DAGGER_TOPICS if args.dagger else None,
        extra={'collection_mode': 'dagger' if args.dagger else 'demonstration',
               'source_contract': 'control_status_epoch_v1'})
    def stop(signum, frame):
        recording.request_stop()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    return finish_recording(recording)


if __name__ == "__main__":
    raise SystemExit(main())
