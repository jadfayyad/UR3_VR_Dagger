"""Right-B recording service. Receives events only; never commands hardware."""
import argparse
from collections import OrderedDict
import fcntl
import json
from pathlib import Path
import queue
import re
import threading
import time

from capture_gripper import GRIPPER_GOAL, decode_goal
from record_episode import start_recording, finish_recording, DAGGER_TOPICS

TOGGLE_TOPIC = "/vr/dataset/toggle"
STATUS_TOPIC = "/dataset/recording_status"


class EventGate:
    """Idempotent delivery across duplicate/reordered ROS/TCP messages."""
    def __init__(self):
        self.last = OrderedDict()

    def accept(self, text):
        event = json.loads(text)
        if (not isinstance(event, dict) or event.get("schema") != 1
                or not isinstance(event.get("session"), str)
                or not re.fullmatch(r"[0-9a-f]{32}", event["session"])
                or type(event.get("sequence")) is not int or event["sequence"] <= 0
                or type(event.get("stamp_ns")) is not int or event["stamp_ns"] <= 0):
            raise ValueError("invalid recording toggle event")
        key = event["session"]
        if event["sequence"] <= self.last.get(key, 0):
            return None
        self.last[key] = event["sequence"]
        self.last.move_to_end(key)
        if len(self.last) > 64:
            self.last.popitem(last=False)
        return event


def reserve_episode(root):
    """Reserve max(existing demoN)+1 atomically, including legacy demo01 names."""
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(match.group(1)) for path in root.iterdir()
               if (match := re.fullmatch(r"demo([0-9]+)", path.name))]
    number = max(numbers, default=0) + 1
    while True:
        output = root / f"demo{number}"
        try:
            output.mkdir()
            return output
        except FileExistsError:
            number += 1


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Bool, String

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/work/config/recording.json"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dagger", action="store_true", help="B records mixed attempts with DAgger provenance")
    args = parser.parse_args()
    args.output_root = args.output_root or Path("/data/bags_dagger" if args.dagger else "/data/bags_clean_table")
    task = json.loads(args.config.read_text()).get("task")
    if not isinstance(task, str) or not task.strip():
        parser.error("config task must be a non-empty string")
    args.output_root.mkdir(parents=True, exist_ok=True)
    # Both ordinary and DAgger services consume the same B topic.
    # Sibling output directories share one input lease, including direct launches.
    lock = (args.output_root.parent / ".button_toggle.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another button recorder already owns B input; stop ordinary/DAgger recorder first")

    rclpy.init()

    class ToggleRecorder(Node):
        def __init__(self):
            super().__init__("dagger_button_recorder" if args.dagger else "dataset_button_recorder")
            self.gate = EventGate()
            self.recording = None
            self.finishing = False
            self.finalizer = None
            self.events = queue.Queue()
            self.latest = {}
            self.state, self.error, self.last_episode = "idle", "", ""
            self.last_ready = None
            self.pub = self.create_publisher(String, STATUS_TOPIC,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.sources = {"/cameras/wrist/image_raw": Image, "/cameras/external/image_raw": Image,
                            "/joint_states": JointState, "/teleop/tcp_actual": PoseStamped,
                            "/teleop/active": Bool, "/teleop/servo/active": Bool,
                            "/teleop/rtde_status": String, GRIPPER_GOAL: String}
            if args.dagger:
                self.sources["/dagger/status"] = String
            self.subscriptions_kept = [self.create_subscription(kind, topic, self.receive(topic), qos_profile_sensor_data)
                                       for topic, kind in self.sources.items()]
            self.toggle_sub = self.create_subscription(String, TOGGLE_TOPIC, self.toggle, 10)
            self.timer = self.create_timer(.05, self.tick)
            self.status_timer = self.create_timer(.5, self.publish_status)
            self.emit("idle")

        def receive(self, topic):
            def callback(msg):
                self.latest[topic] = time.monotonic(), msg
            return callback

        def missing(self):
            now = time.monotonic()
            missing = [topic for topic in self.sources
                       if topic not in self.latest or now-self.latest[topic][0] > .5]
            if not missing and self.latest["/teleop/tcp_actual"][1].header.frame_id != "base":
                missing.append("TCP frame must be base")
            return missing

        def publish_status(self):
            if not rclpy.ok():
                return
            body = {"state": self.state, "episode": self.recording.output.name if self.recording else self.last_episode,
                    "task": task, "ready": not self.missing(), "error": self.error,
                    "collection_mode": "dagger" if args.dagger else "demonstration",
                    "output_root": str(args.output_root),
                    "stamp_ns": self.get_clock().now().nanoseconds}
            self.pub.publish(String(data=json.dumps(body)))

        def emit(self, state, error=""):
            self.state, self.error = state, error
            name = self.recording.output.name if self.recording else self.last_episode
            print(f"DATASET {state.upper()} {name} {error}", flush=True)
            self.publish_status()

        def toggle(self, msg):
            try:
                event = self.gate.accept(msg.data)
            except (ValueError, TypeError) as exc:
                self.get_logger().warning("Ignoring recording event: " + str(exc))
                return
            if event is None:
                return
            if self.finishing:
                self.get_logger().warning("Still finalizing the previous bag; wait for IDLE before pressing B again")
                return
            if self.recording is not None:
                self.recording.metadata["stop_button_event"] = event
                self.stop()
                return
            missing = self.missing()
            if missing:
                self.emit("error", "No fresh data: " + ", ".join(missing))
                return
            output = None
            try:
                goal = decode_goal(self.latest[GRIPPER_GOAL][1].data)
                output = reserve_episode(args.output_root)
                extra = {"start_button_event": event, "recording_control": "right B toggle"}
                extra.update(collection_mode='dagger' if args.dagger else 'demonstration',
                             source_contract='control_status_epoch_v1')
                self.recording = start_recording(output, task, goal, reserved=True, capture_output=True,
                    extra=extra, topics=DAGGER_TOPICS if args.dagger else None)
                if goal is None:
                    print("DATASET WARNING: initial gripper goal unknown; conversion will require a known initial value", flush=True)
                self.emit("starting")
                threading.Thread(target=self.read_logs, args=(self.recording,), daemon=True).start()
            except (OSError, ValueError) as exc:
                if output is not None:
                    try:output.rmdir()  # Only remove this attempt's empty reservation.
                    except OSError:pass
                self.recording = None
                self.emit("error", str(exc))

        def read_logs(self, recording):
            try:
                for line in recording.child.stdout:
                    print(line, end="", flush=True)
                    if "Recording..." in line:
                        self.events.put(("recording", recording, None))
            finally:
                recording.child.stdout.close()

        def finalize(self, recording):
            try:
                code = finish_recording(recording, timeout=45)
                self.events.put(("finished", recording, code))
            except Exception as exc:
                self.events.put(("failed", recording, str(exc)))

        def stop(self):
            self.finishing = True
            self.emit("stopping")
            self.recording.request_stop()
            self.finalizer = threading.Thread(target=self.finalize, args=(self.recording,))
            self.finalizer.start()

        def tick(self):
            while True:
                try:
                    kind, recording, value = self.events.get_nowait()
                except queue.Empty:
                    break
                if recording is not self.recording:
                    continue
                if kind == "recording" and not self.finishing:
                    self.emit("recording")
                elif kind in ("finished", "failed"):
                    self.last_episode = recording.output.name
                    self.recording, self.finishing = None, False
                    if kind == "finished" and value == 0:
                        self.emit("idle")
                    else:
                        self.emit("error", f"Bag finalized with result: {value}; inspect episode.json")
            if self.recording is not None and not self.finishing and self.recording.child.poll() is not None:
                self.stop()
            ready = not self.missing()
            if ready != self.last_ready:
                print("DATASET " + ("READY: press right B" if ready else "WAITING for cameras/robot"), flush=True)
                self.last_ready = ready

        def close(self):
            if self.recording is not None and not self.finishing:
                self.recording.metadata["stop_reason"] = "button service shutdown"
                self.stop()
            if self.finalizer is not None:
                self.finalizer.join(timeout=52)

    node = ToggleRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Humble can race SIGTERM with wait-set construction and raise RCLError
        # instead of ExternalShutdownException. Only suppress after shutdown.
        if rclpy.ok():
            raise
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
        lock.close()


if __name__ == "__main__":
    main()
