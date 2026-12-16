"""Inspect/convert raw Humble bags in the Python 3.12 LeRobot environment.

Examples:
  uv run python scripts/bag_dataset.py inspect data/bags/demo01
  uv run python scripts/bag_dataset.py convert data/bags/demo01 --root data/lerobot/demo01 --repo-id local/ur3-demo
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import shutil
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from capture_gripper import GRIPPER_GOAL, decode_goal, grip_value
from recording_guard import minimum_free_bytes
from actual_tcp_actions import actual_action_rows
from gripper_feedback_schema import GRIPPER_STATE, GRIPPER_MAX_AGE_S, decode_gripper_state

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
WRIST, EXTERNAL = "/cameras/wrist/image_raw", "/cameras/external/image_raw"
TARGET, ACTUAL, JOINT = "/teleop/target_pose", "/teleop/tcp_actual", "/joint_states"
GRIP, ACTIVE, SERVO_ACTIVE, STATUS = "/team_1/gripper_command", "/teleop/active", "/teleop/servo/active", "/teleop/rtde_status"
COMMAND_REJECTION = "COMMAND_REJECTED_RELEASE_TO_REARM: Collision guard rejected command path"
CLUTCH = "/vr/right_hand/active"
POSE_STATUS, TRACKING_STATUS = "/teleop/pose_status", "/teleop/tracking_status"
REQUIRED = [WRIST, EXTERNAL, ACTUAL, JOINT, CLUTCH, ACTIVE, SERVO_ACTIVE, STATUS]
MEASURED_REQUIRED = [WRIST, EXTERNAL, ACTUAL, JOINT, STATUS]
SELECTED_GRIP = "/teleop/gripper_command"
RECORDED = REQUIRED + [GRIPPER_STATE, SELECTED_GRIP, TARGET, GRIP, GRIPPER_GOAL, POSE_STATUS, TRACKING_STATUS]
ACTION_NAMES = ["tcp_x", "tcp_y", "tcp_z", "rot_c0_x", "rot_c0_y", "rot_c0_z", "rot_c1_x", "rot_c1_y", "rot_c1_z", "gripper_closure"]
STATE_NAMES = JOINTS + ACTION_NAMES[:-1]


def bag_path(path):
    return path / "bag" if (path / "bag").is_dir() else path


def events(path):
    with AnyReader([bag_path(path)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        connections = [c for c in reader.connections if c.topic in RECORDED]
        for connection, timestamp, raw in reader.messages(connections=connections):
            yield connection.topic, timestamp, reader.deserialize(raw, connection.msgtype)


def initial_gripper(path, override=None):
    if override is not None:
        if not math.isfinite(override) or not 0 <= override <= 1:
            raise ValueError("initial-gripper must be in [0, 1]")
        return grip_value(str(override))
    metadata = path / "episode.json"
    if metadata.exists():
        goal = json.loads(metadata.read_text()).get("initial_gripper_goal")
        if goal is not None:
            decoded = decode_goal(json.dumps(goal))
            if decoded is not None:
                return decoded["g"]
    return None


def pose_vector(msg):
    if msg.header.frame_id != "base":
        raise ValueError(f"expected base, got {msg.header.frame_id!r}")
    p, q = msg.pose.position, msg.pose.orientation
    quaternion = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("invalid quaternion")
    x, y, z, w = quaternion / norm
    # Column-major concatenation of the first TWO columns, not R[:,:2].flatten().
    values = np.array([p.x, p.y, p.z,
                       1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w),
                       2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("non-finite TCP pose")
    return values


def rgb(msg):
    if msg.encoding not in ("rgb8", "bgr8") or msg.step < msg.width * 3:
        raise ValueError(f"unsupported camera encoding/step: {msg.encoding}")
    pixels = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    pixels = pixels[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return np.ascontiguousarray(pixels[:, :, ::-1] if msg.encoding == "bgr8" else pixels)


def sample(latest, now, max_age_ns, clutch_started_ns=None, seed_gripper=None,
           seen_known_goal=False, servo_started_ns=None, include_gripper_state=False, include_command_rejections=False, action_source="vr_target"):
    # The raw VR topic can be discovered later than robot/controller telemetry.
    # Before its FIRST message, use the effective controller state. A delayed raw
    # heartbeat during tracking is admissible only with a live accepted target
    # and all three controller indicators agreeing. A delayed released button
    # needs explicit RELEASED/IDLE upstream evidence before labeling a pause.
    required_topics = MEASURED_REQUIRED if action_source == "actual_next" else REQUIRED
    missing = [topic for topic in required_topics if topic != CLUTCH and topic not in latest]
    if missing:
        return None, "missing " + missing[0]
    for topic in required_topics:
        if topic == CLUTCH:
            continue
        received, msg = latest[topic]
        if now - received > max_age_ns:
            return None, "stale " + topic
        if hasattr(msg, "header"):
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if stamp <= 0 or not -30_000_000 <= now - stamp <= max_age_ns:
                return None, "bad header time " + topic
    status = latest[STATUS][1].data
    rejected_motion = include_command_rejections and status == COMMAND_REJECTION
    if status not in ("TRACKING", "IDLE", "READY_RELEASED") and not rejected_motion:
        return None, "robot " + status
    try:
        # The robot stops following the old target when the physical clutch is
        # released. A no-op pose action is measured TCP, NOT the last distant goal.
        phase = "pause"
        controller_arming = False
        target = latest[ACTUAL][1]
        initial_control = CLUTCH not in latest
        stale_clutch = not initial_control and now-latest[CLUTCH][0] > max_age_ns
        auxiliary_warnings=[]
        if action_source == 'actual_next':
            # Future measured TCP labels do not depend on accepted VR goals or clutch state.
            # Never synthesize a missing measurement; only auxiliary control topics are optional.
            phase = 'command_rejected' if rejected_motion else ('tracking' if status == 'TRACKING' else 'pause')
            for topic in (ACTIVE, SERVO_ACTIVE, CLUTCH):
                if topic not in latest:
                    auxiliary_warnings.append('missing '+topic)
                elif now-latest[topic][0] > max_age_ns:
                    auxiliary_warnings.append('stale '+topic)
        else:
            controller_tracking = (latest[ACTIVE][1].data and latest[SERVO_ACTIVE][1].data
                                   and status == "TRACKING")
            confirmed_pause = (stale_clutch and not latest[CLUTCH][1].data
                               and not latest[ACTIVE][1].data and not latest[SERVO_ACTIVE][1].data
                               and status in ("IDLE", "READY_RELEASED")
                               and POSE_STATUS in latest and latest[POSE_STATUS][1].data == "RELEASED"
                               and TRACKING_STATUS in latest and latest[TRACKING_STATUS][1].data == "IDLE")
            if stale_clutch and not rejected_motion and not (confirmed_pause or controller_tracking and TARGET in latest):
                return None, "stale " + CLUTCH
            if rejected_motion:
                phase = "command_rejected"
            elif initial_control or stale_clutch:
                if controller_tracking and TARGET in latest:
                    received, target = latest[TARGET]
                    stamp = target.header.stamp.sec * 10**9 + target.header.stamp.nanosec
                    if now - received > max_age_ns or not -30_000_000 <= now - stamp <= max_age_ns:
                        return None, "stale " + TARGET
                    phase = "tracking"
                elif (initial_control and status == "IDLE"
                      and latest[ACTIVE][1].data and latest[SERVO_ACTIVE][1].data
                      and servo_started_ns is not None and 0 <= now-servo_started_ns <= max_age_ns
                      and TARGET in latest
                      and POSE_STATUS in latest and latest[POSE_STATUS][1].data == "TRACKING"
                      and TRACKING_STATUS in latest and latest[TRACKING_STATUS][1].data == "TRACKING"):
                    # Servo activation and the RTDE status are separate streams.
                    # Until RTDE acknowledges tracking, keep a no-op action during
                    # this bounded startup transition, never an unaccepted goal.
                    received, pending = latest[TARGET]
                    stamp = pending.header.stamp.sec * 10**9 + pending.header.stamp.nanosec
                    if now-received > max_age_ns or not -30_000_000 <= now-stamp <= max_age_ns:
                        return None, "stale " + TARGET
                    pose_vector(pending)
                    phase, controller_arming = "reanchor", True
                elif not latest[SERVO_ACTIVE][1].data and status in ("IDLE", "READY_RELEASED"):
                    # There is positive evidence of no executed motion command;
                    # no physical Trigger state is fabricated or backfilled.
                    phase = "pause"
                else:
                    return None, "awaiting initial accepted controller state"
            elif latest[CLUTCH][1].data:
                phase = "reanchor"
                target_entry = latest.get(TARGET)
                new_target = (target_entry is not None and clutch_started_ns is not None
                              and target_entry[0] >= clutch_started_ns)
                tracking = controller_tracking and new_target
                if tracking:
                    received, target = target_entry
                    stamp = target.header.stamp.sec * 10**9 + target.header.stamp.nanosec
                    if now - received > max_age_ns or not -30_000_000 <= now - stamp <= max_age_ns:
                        return None, "stale " + TARGET
                    phase = "tracking"
                elif clutch_started_ns is None or now - clutch_started_ns > max_age_ns:
                    return None, "clutch held without fresh accepted target"
        g = seed_gripper
        grip_topic = SELECTED_GRIP if SELECTED_GRIP in latest else GRIP
        if grip_topic in latest:
            g = grip_value(latest[grip_topic][1].data)
        if GRIPPER_GOAL in latest:
            received, held = latest[GRIPPER_GOAL]
            if now - received > max_age_ns:
                return None, "stale " + GRIPPER_GOAL
            goal = decode_goal(held.data)
            if goal is None:
                if seen_known_goal or g is None:
                    return None, "unknown gripper goal"
            elif not -30_000_000 <= now - goal["stamp_ns"] <= max_age_ns:
                return None, "bad header time " + GRIPPER_GOAL
            # A direct raw command can arrive slightly before the observer echo.
            if goal is not None and ((goal.get("source_topic") == SELECTED_GRIP and grip_topic != SELECTED_GRIP)
                                     or grip_topic not in latest or goal["source_ros_ns"] >= latest[grip_topic][0]):
                g = goal["g"]
        if g is None:
            return None, "unknown gripper goal"
        joints = latest[JOINT][1]
        if len(set(joints.name)) != len(joints.name):
            raise ValueError("duplicate joint names")
        positions = dict(zip(joints.name, joints.position))
        q = np.array([positions[name] for name in JOINTS], dtype=np.float32)
        if not np.isfinite(q).all():
            raise ValueError("non-finite joints")
        action = np.concatenate((pose_vector(target), [g])).astype(np.float32)
        state = np.concatenate((q, pose_vector(latest[ACTUAL][1]))).astype(np.float32)
        feedback = None
        if include_gripper_state:
            if GRIPPER_STATE not in latest:
                return None, 'missing '+GRIPPER_STATE
            received, message = latest[GRIPPER_STATE]
            if now-received > GRIPPER_MAX_AGE_S*1e9:
                return None, 'stale '+GRIPPER_STATE
            feedback = decode_gripper_state(message.data, now)
            state = np.concatenate((state, [feedback['position_norm']])).astype(np.float32)
        images = {"observation.images.wrist": rgb(latest[WRIST][1]),
                  "observation.images.external": rgb(latest[EXTERNAL][1])}
        return {"action": action, "observation.state": state, **images,
                "_phase": phase, "_initial_controller_state": initial_control,
                "_stale_clutch_tracking": stale_clutch and phase == "tracking",
                "_stale_clutch_pause": stale_clutch and phase == "pause",
                "_controller_arming": controller_arming, "_gripper_feedback": feedback,
                "_source_rejection": status if rejected_motion else None, "_auxiliary_warnings": auxiliary_warnings}, None
    except (ValueError, KeyError, TypeError) as exc:
        return None, "invalid " + str(exc)


def frames(path, fps, max_age, initial_gripper_override=None, include_gripper_state=False, include_command_rejections=False, action_source="vr_target"):
    """Causal resampling by bag receipt time; memory holds just the latest messages.

    All messages received at/before a grid point are applied before it is sampled.
    Header timestamps are additionally checked for freshness. No future interpolation.
    """
    latest, start, index = {}, None, 0
    seed = initial_gripper(path, initial_gripper_override)
    clutch_started_ns = None
    seen_known_goal = False
    servo_started_ns = None
    for topic, timestamp, msg in events(path):
        if start is None:
            start = timestamp
        tick = start + round(index * 1e9 / fps)
        while tick < timestamp:
            frame, reason = sample(latest, tick, round(max_age * 1e9), clutch_started_ns, seed,
                                   seen_known_goal, servo_started_ns, include_gripper_state, include_command_rejections, action_source)
            yield tick, frame, reason
            index += 1
            tick = start + round(index * 1e9 / fps)
        if topic == CLUTCH:
            previous = latest.get(CLUTCH)
            if msg.data and (previous is None or not previous[1].data):
                clutch_started_ns = timestamp
            elif not msg.data:
                clutch_started_ns = None
        if topic == GRIPPER_GOAL:
            try:
                seen_known_goal = seen_known_goal or decode_goal(msg.data) is not None
            except ValueError:
                pass
        if topic == SERVO_ACTIVE:
            previous = latest.get(SERVO_ACTIVE)
            if msg.data and (previous is None or not previous[1].data):
                servo_started_ns = timestamp
            elif not msg.data:
                servo_started_ns = None
        latest[topic] = timestamp, msg
    # Flush a final grid point only if supported by the recorded time interval.
    if start is not None and tick <= timestamp:
        frame, reason = sample(latest, tick, round(max_age * 1e9), clutch_started_ns, seed,
                               seen_known_goal, servo_started_ns, include_gripper_state, include_command_rejections, action_source)
        yield tick, frame, reason


def quality(args):
    rejected, startup, invalid, phases = Counter(), Counter(), Counter(), Counter()
    valid = run = longest = 0
    initial_controller_frames = 0
    stale_clutch_tracking_frames = 0
    stale_clutch_pause_frames = 0
    controller_arming_frames = 0
    first_grid_ns = None
    first_ns = last_ns = None
    shapes = None
    auxiliary_warnings=Counter()
    metadata_path = args.path/'episode.json'
    if metadata_path.exists():
        source_metadata = json.loads(metadata_path.read_text())
        if source_metadata.get('stop_reason')=='low_disk_space':
            invalid['recording stopped automatically: low disk space'] += 1
        if source_metadata.get('forced_shutdown') or source_metadata.get('recorder_exit_code',0) != 0:
            invalid['recorder did not finish cleanly'] += 1
    for timestamp, frame, reason in frames(args.path, args.fps, args.max_age, args.initial_gripper, getattr(args,'include_gripper_state',False), getattr(args,'include_command_rejections',False), getattr(args,'action_source','vr_target')):
        if first_grid_ns is None:
            first_grid_ns = timestamp
        if frame is not None:
            current_shapes = tuple(frame[key].shape for key in ("observation.images.wrist", "observation.images.external"))
            if shapes is None:
                shapes = current_shapes
            elif current_shapes != shapes:
                frame, reason = None, "camera geometry changed"
        if frame is None:
            rejected[reason] += 1
            (startup if first_ns is None else invalid)[reason] += 1
            if first_ns is None:
                # Only brief acquisition of the first live sensor messages may
                # shift t=0. Waiting for Grip or recovery must never trim a task.
                if not reason.startswith("missing ") or timestamp-first_grid_ns > args.max_age*1e9:
                    invalid["invalid episode beginning: " + reason] += 1
            run = 0
        else:
            if first_ns is None:
                first_ns = timestamp
            phases[frame["_phase"]] += 1
            auxiliary_warnings.update(frame.get("_auxiliary_warnings",[]))
            initial_controller_frames += int(frame["_initial_controller_state"])
            stale_clutch_tracking_frames += int(frame["_stale_clutch_tracking"])
            stale_clutch_pause_frames += int(frame["_stale_clutch_pause"])
            controller_arming_frames += int(frame["_controller_arming"])
            valid += 1
            run += 1
            longest = max(longest, run)
        last_ns = timestamp
    return {"action_source":getattr(args,'action_source','vr_target'),
            "validation_profile":"measured_actual" if getattr(args,'action_source','vr_target')=='actual_next' else 'accepted_vr_target',
            "auxiliary_topic_warnings":dict(auxiliary_warnings),
            "valid_grid_frames": valid, "longest_contiguous_frames": longest,
            "rejected_grid_frames": dict(rejected), "startup_excluded_grid_frames": dict(startup),
            "invalid_after_start": dict(invalid), "phase_grid_frames": dict(phases),
            "initial_controller_state_frames": initial_controller_frames,
            "stale_clutch_tracking_frames": stale_clutch_tracking_frames,
            "stale_clutch_pause_frames": stale_clutch_pause_frames,
            "controller_arming_frames": controller_arming_frames,
            "included_command_rejection_frames": phases["command_rejected"],
            "episode_start_bag_ns": first_ns, "episode_end_bag_ns": last_ns,
            "conversion_ready": valid >= args.min_frames and not invalid,
            "episode_count": 1 if valid >= args.min_frames and not invalid else 0}


def inspect_bag(args):
    stats = defaultdict(lambda: {"count": 0, "first": None, "last": None, "max_gap_s": 0.})
    target_frames, encodings, grips = Counter(), Counter(), []
    for topic, timestamp, msg in events(args.path):
        row = stats[topic]
        if row["last"] is not None:
            row["max_gap_s"] = max(row["max_gap_s"], (timestamp-row["last"])/1e9)
        if row["first"] is None:
            row["first"] = timestamp
        row["last"] = timestamp
        row["count"] += 1
        if topic == TARGET:
            target_frames[msg.header.frame_id] += 1
        if topic in (WRIST, EXTERNAL):
            encodings[f"{topic}: {msg.width}x{msg.height} {msg.encoding}"] += 1
        if topic == GRIP:
            try:
                value = grip_value(msg.data)
                if len(grips) < 10:
                    grips.append({"bag_ns": timestamp, "g": value})
            except ValueError:
                grips.append({"invalid": msg.data})
    for row in stats.values():
        duration = (row["last"]-row["first"])/1e9
        row["hz"] = (row["count"]-1)/duration if duration else 0.
    summary = quality(args)
    report = {"topics": dict(stats), "missing_topics": sorted((set(MEASURED_REQUIRED if args.action_source=="actual_next" else REQUIRED)-{CLUTCH} | ({GRIPPER_STATE} if args.include_gripper_state else set()))-set(stats)),
              "target_frames": dict(target_frames), "camera_formats": dict(encodings),
              "first_gripper_events": grips, **summary,
              "default_conversion_action_source": "actual_next", "default_action_offset_frames": 1,
              "fps": args.fps, "max_age_s": args.max_age}
    print(json.dumps(report, indent=2))
    return 0 if summary["conversion_ready"] else 1


def require_output_space(root):
    directory=Path(root).parent
    while not directory.exists():directory=directory.parent
    free=shutil.disk_usage(directory).free;required=minimum_free_bytes()
    if free<required:
        raise ValueError(f'Insufficient disk space for conversion: {free/1024**3:.2f} GiB free, need {required/1024**3:.2f} GiB reserve')


def convert(args):
    metadata_path = args.path / "episode.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()).get('collection_mode') == 'dagger':
        raise ValueError('Mixed DAgger bag: use export_dagger.py; autonomous actions are not expert labels')
    task = args.task
    if task is None and metadata_path.exists():
        task = json.loads(metadata_path.read_text())["task"]
    if not task:
        raise ValueError("supply --task or pass an episode directory with episode.json")
    if args.root.exists():
        raise ValueError("output root already exists; choose a new directory")
    require_output_space(args.root)
    summary = quality(args)
    if not summary["conversion_ready"]:
        raise ValueError("Cannot create one continuous episode: " + json.dumps(summary)
                         + ". Pauses are included; faults or missing live data must not be silently joined.")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    dataset, count, first_ns, last_ns = None, 0, None, None
    gripper_rows = []
    source_events = []
    rows = frames(args.path, args.fps, args.max_age, args.initial_gripper, getattr(args,'include_gripper_state',False), getattr(args,'include_command_rejections',False), getattr(args,'action_source','vr_target'))
    if args.action_source == 'actual_next':
        rows = actual_action_rows(rows, args.action_offset_frames)
    for timestamp, frame, reason in rows:
        if frame is None:
            continue
        frame.pop('_auxiliary_warnings',None)
        rejected = frame.pop('_source_rejection', None)
        if rejected:
            source_events.append({'frame_index': count, 'bag_ns': timestamp, 'source_status': rejected})
        feedback = frame.pop('_gripper_feedback', None)
        if args.include_gripper_state:
            gripper_rows.append({'frame_index': count, 'bag_ns': timestamp, **feedback})
        frame.pop("_phase")
        frame.pop("_initial_controller_state")
        frame.pop("_stale_clutch_tracking")
        frame.pop("_stale_clutch_pause")
        frame.pop("_controller_arming")
        if dataset is None:
            features = {"action": {"dtype": "float32", "shape": (10,), "names": ACTION_NAMES},
                        "observation.state": {"dtype": "float32", "shape": (16 if args.include_gripper_state else 15,),
                                              "names": STATE_NAMES + (["gripper_actual"] if args.include_gripper_state else [])}}
            for key in ("observation.images.wrist", "observation.images.external"):
                features[key] = {"dtype": "image" if args.images else "video", "shape": frame[key].shape,
                                 "names": ["height", "width", "channels"]}
            dataset = LeRobotDataset.create(repo_id=args.repo_id, root=args.root, fps=args.fps,
                                            robot_type="ur3_robotiq", features=features,
                                            use_videos=not args.images,
                                            rgb_encoder=None if args.images else RGBEncoderConfig(vcodec="h264", crf=18, preset="fast"),
                                            encoder_threads=2)
        if count == 0:
            first_ns = timestamp
        last_ns = timestamp
        if count % args.fps == 0:
            require_output_space(args.root)
        dataset.add_frame({**frame, "task": task})
        count += 1
    dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    provenance = {"source_bag": str(bag_path(args.path).resolve()), "frame": "base",
                  "fps": args.fps, "max_age_s": args.max_age, "rotation6d": "R[:,0] followed by R[:,1]",
                  "quaternion_order": "xyzw", "resampling": "causal, bag receipt time; header freshness checked",
                  "gripper": "last observed command, bridge defaults open=0 close=255; unknown initial value excluded",
                  "initial_gripper_override": args.initial_gripper,
                  "pause_action": "actual TCP pose + held gripper goal",
                  "reanchor": "actual TCP until a fresh goal from the new clutch interval is accepted",
                  "end": "end of recorded messages after operator stops recording",
                  "segments": [{"first_bag_ns": first_ns, "last_bag_ns": last_ns, "frames": count}],
                  "quality": summary,
                  "state_schema": "ur3_tcp_gripper_v3" if args.include_gripper_state else "ur3_tcp_v2",
                  "gripper_feedback": "measured POS at observation t; raw POS/PRE/OBJ/STA in gripper_feedback.jsonl" if args.include_gripper_state else "not included",
                  "include_command_rejections": getattr(args,"include_command_rejections",False),
                  "included_command_rejection_frames": len(source_events),
                  "action_source": args.action_source,
                  "action_offset_frames": args.action_offset_frames if args.action_source == 'actual_next' else 0,
                  "action_offset_s": args.action_offset_frames/args.fps if args.action_source == 'actual_next' else 0,
                  "action_pose": "measured TCP at t+offset; final measured pose held at episode tail" if args.action_source == 'actual_next' else "VR target during tracking; measured TCP during pause/reanchor",
                  "gripper_alignment": "held target command at observation time t, not shifted"}
    if args.action_source == 'actual_next':
        provenance['pause_action'] = 'measured TCP at t+offset, including pauses'
        provenance['reanchor'] = 'same measured future TCP rule; no VR target used as label'
    (args.root / "capture_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if source_events:
        with (args.root/'conversion_events.jsonl').open('x') as log:
            for row in source_events:log.write(json.dumps(row)+'\n')
    if args.include_gripper_state:
        with (args.root/'gripper_feedback.jsonl').open('x') as log:
            for row in gripper_rows:
                log.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps({"root": str(args.root), "episodes": 1, "frames": count}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "convert"):
        command = commands.add_parser(name)
        command.add_argument("path", type=Path)
        command.add_argument("--fps", type=int, default=30)
        command.add_argument("--max-age", type=float, default=.15)
        command.add_argument("--initial-gripper", type=float,
                             help="Explicitly known initial closure for legacy bags; never inferred from a future command")
        command.add_argument("--min-frames", type=int, default=8)
        command.add_argument('--action-source', choices=['actual_next','vr_target'], default='actual_next',
                             help='Measured actual-next labels use sensor quality; vr_target requires legacy control-state checks')
        command.add_argument('--include-command-rejections', action='store_true',
            help='Explicit review mode: retain measured TCP across collision command refusals, mark source events; actual_next only')
        command.add_argument('--include-gripper-state', action='store_true',
                             help='v3: append measured gripper closure to state; requires fresh feedback, never substitutes goal')
        if name == "convert":
            command.add_argument('--action-offset-frames', type=int, default=1,
                                 help='Future measured TCP offset on the dataset grid; independent of inference latency')
            command.add_argument("--root", type=Path, required=True)
            command.add_argument("--repo-id", required=True)
            command.add_argument("--task")
            command.add_argument("--images", action="store_true", help="Store images instead of encoded videos")
    args = parser.parse_args()
    if args.fps <= 0 or not math.isfinite(args.max_age) or args.max_age <= 0:
        parser.error("fps and max-age must be positive")
    if args.include_command_rejections and args.action_source != 'actual_next':
        parser.error('include-command-rejections requires actual_next measured pose labels')
    if args.command == 'convert' and args.action_offset_frames < 1:
        parser.error('action-offset-frames must be positive')
    if args.min_frames <= 0:
        parser.error("min-frames must be positive")
    try:
        return inspect_bag(args) if args.command == "inspect" else convert(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
