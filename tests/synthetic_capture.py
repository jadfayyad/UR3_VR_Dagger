"""Integration checks using real serialized ROS2 bags; no robot or ROS runtime needed.

Run: uv run python tests/synthetic_capture.py
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bag_dataset as m
from capture_gripper import GripperGoal, decode_goal

BASE_NS = 1700000000 * 10**9


def make_bag(root, mode="normal"):
    store = get_typestore(Stores.ROS2_HUMBLE)
    t = store.types
    goal = GripperGoal(m.SELECTED_GRIP if mode == "ignored_vr_grip" else None)
    if mode != "unknown_start":
        goal.update("0.251", BASE_NS - 2*10**9)
        (root / "episode.json").write_text(json.dumps({"task": "synthetic pause and reanchor",
            "initial_gripper_goal": json.loads(goal.payload(BASE_NS-10**9))}))
    else:
        (root / "episode.json").write_text(json.dumps({"task": "unknown initial goal"}))
    def header(ns, frame="base"):
        return t["std_msgs/msg/Header"](t["builtin_interfaces/msg/Time"](ns//10**9, ns%10**9), frame)
    def pose(ns, x, q):
        return t["geometry_msgs/msg/PoseStamped"](header(ns), t["geometry_msgs/msg/Pose"](
            t["geometry_msgs/msg/Point"](x,.2,.3), t["geometry_msgs/msg/Quaternion"](*q)))
    kinds = {m.GRIPPER_STATE:"std_msgs/msg/String", m.WRIST:"sensor_msgs/msg/Image", m.EXTERNAL:"sensor_msgs/msg/Image",
             m.JOINT:"sensor_msgs/msg/JointState", m.TARGET:"geometry_msgs/msg/PoseStamped",
             m.ACTUAL:"geometry_msgs/msg/PoseStamped", m.GRIP:"std_msgs/msg/String",
             m.CLUTCH:"std_msgs/msg/Bool", m.ACTIVE:"std_msgs/msg/Bool",
             m.SERVO_ACTIVE:"std_msgs/msg/Bool", m.STATUS:"std_msgs/msg/String",
             m.GRIPPER_GOAL:"std_msgs/msg/String",m.POSE_STATUS:"std_msgs/msg/String",
             m.TRACKING_STATUS:"std_msgs/msg/String"}
    with Writer(root / "bag", version=9) as writer:
        conns = {topic:writer.add_connection(topic,kind,typestore=store) for topic,kind in kinds.items()}
        for i in range(120):
            ns = BASE_NS + round(i*1e9/30)
            clutch = 10 <= i < 40 or 70 <= i < 100
            tracking = clutch and i not in (10,70)
            status = "TRACKING" if tracking else "IDLE"
            if mode in ('command_rejection','rejection_camera_gap') and i in (20,21):
                status = m.COMMAND_REJECTION
            if mode == 'other_robot_fault' and i == 20:
                status = 'EXECUTION_FAULT_RESTART_REQUIRED: fake error'
            if mode == "fault" and i == 55:
                status = "SERVO_HALT_RELEASE_TO_REARM: status=2"
            if (mode == "rtde_start_transition" and i == 11
                    or mode == "rtde_stuck_idle" and 11<=i<40):
                status = "IDLE"
            messages = {
                m.ACTUAL:pose(ns,.1+i*.001,(0.,0.,0.,1.)),
                m.JOINT:t["sensor_msgs/msg/JointState"](header(ns),list(reversed(m.JOINTS)),
                    np.arange(6,dtype=np.float64),np.array([],dtype=np.float64),np.array([],dtype=np.float64)),
                m.CLUTCH:t["std_msgs/msg/Bool"](clutch),
                m.ACTIVE:t["std_msgs/msg/Bool"](tracking),
                m.SERVO_ACTIVE:t["std_msgs/msg/Bool"](tracking),
                m.STATUS:t["std_msgs/msg/String"](status)}
            if mode != "pause_jitter_no_evidence":
                pose_status = "TRACKING" if clutch else "RELEASED"
                if (mode == "lost_clutch" and 57<=i<60
                        or mode == "pause_jitter_fault" and i == 54):
                    pose_status = "STALE_RELEASE_TO_REARM"
                messages[m.POSE_STATUS] = t["std_msgs/msg/String"](pose_status)
                messages[m.TRACKING_STATUS] = t["std_msgs/msg/String"]("TRACKING" if tracking else "IDLE")
            if tracking and not (mode in ("stale_target", "jitter_and_stale_target") and 20<=i<30):
                messages[m.TARGET] = pose(ns,.8 if i<40 else .6,(0.,0.,2**-.5,2**-.5))
            if mode == "delayed_active" and i < 30:
                messages.pop(m.ACTIVE)
            if mode == "lost_clutch" and 50<=i<60:
                messages.pop(m.CLUTCH)
            if mode in ("delayed_clutch", "rtde_start_transition", "rtde_stuck_idle") and i < 30:
                messages.pop(m.CLUTCH)
            if mode in ("tracking_jitter", "jitter_and_stale_target") and 20<=i<26:
                messages.pop(m.CLUTCH)
            if mode in ("pause_jitter", "pause_jitter_fault", "pause_jitter_no_evidence") and 50<=i<56:
                messages.pop(m.CLUTCH)
            if i == 45 or mode == "unknown_start" and i == 8:
                command = "0.8" if i == 45 else "0.251"
                goal.update(command,ns)
                messages[m.GRIP] = t["std_msgs/msg/String"](command)
            if mode == "ignored_vr_grip" and i == 50:
                messages[m.GRIP] = t["std_msgs/msg/String"]("0.0")
            if mode == "observer_reset" and i == 50:
                goal = GripperGoal()
            messages[m.GRIPPER_GOAL] = t["std_msgs/msg/String"](goal.payload(ns))
            if mode in ('measured_gripper', 'missing_gripper_feedback', 'invalid_gripper_feedback'):
                value=32 if i<45 else 128
                payload={'schema':1,'valid':not (mode=='invalid_gripper_feedback' and i==50),
                         'stamp_ns':ns,'activation_status':3,'object_status':0 if i<45 else 2,
                         'position':value,'position_norm':value/255,
                         'requested_position':64 if i<45 else 204}
                if not (mode=='missing_gripper_feedback' and 50<=i<65):
                    messages[m.GRIPPER_STATE]=t['std_msgs/msg/String'](json.dumps(payload))
            for topic in (m.WRIST,m.EXTERNAL):
                if ((mode == "camera_gap" and 30<=i<40) or (mode=="rejection_camera_gap" and 20<=i<32)) and topic == m.WRIST:
                    continue
                messages[topic] = t["sensor_msgs/msg/Image"](header(ns,"camera"),16,16,"rgb8",0,48,
                    np.full(16*16*3,i,dtype=np.uint8))
            for topic,msg in messages.items():
                writer.write(conns[topic],ns,store.serialize_cdr(msg,kinds[topic]))


def options(path):
    return argparse.Namespace(path=path,fps=30,max_age=.15,initial_gripper=None,min_frames=8)


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ur3-episode-test-")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_episode_includes_beginning_pauses_reanchors_and_tail(self):
        make_bag(self.root)
        rows = list(m.frames(self.root,30,.15))
        self.assertEqual(len(rows),120)
        self.assertTrue(all(frame is not None for _,frame,_ in rows))
        q = m.quality(options(self.root))
        self.assertTrue(q["conversion_ready"])
        self.assertEqual(q["episode_count"],1)
        self.assertEqual(q["longest_contiguous_frames"],120)
        self.assertEqual(q["phase_grid_frames"],{"pause":60,"reanchor":2,"tracking":58})
        self.assertEqual(q["episode_end_bag_ns"],BASE_NS+round(119*1e9/30))
        for i in (0,10,40,45,69,70,100,119):
            np.testing.assert_allclose(rows[i][1]["action"][:9],rows[i][1]["observation.state"][6:])
        self.assertAlmostEqual(float(rows[44][1]["action"][-1]),64/255,places=6)
        self.assertAlmostEqual(float(rows[45][1]["action"][-1]),.8,places=6)
        np.testing.assert_allclose(rows[11][1]["action"][3:9],[0,1,0,-1,0,0],atol=1e-6)
        np.testing.assert_allclose(rows[11][1]["observation.state"][:6],[5,4,3,2,1,0])
        self.assertAlmostEqual(float(rows[71][1]["action"][0]),.6,places=6)

    def test_data_loss_and_faults_do_not_get_joined_or_split(self):
        for mode in ("camera_gap","fault","lost_clutch","stale_target","observer_reset",
                     "jitter_and_stale_target","pause_jitter_fault","pause_jitter_no_evidence","rtde_stuck_idle"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix="ur3-bad-episode-") as folder:
                root = Path(folder)
                make_bag(root,mode)
                q = m.quality(options(root))
                self.assertFalse(q["conversion_ready"])
                self.assertEqual(q["episode_count"],0)
                self.assertTrue(q["invalid_after_start"])
                args = options(root)
                args.root, args.task = root / "must-not-exist", "bad episode"
                with self.assertRaises(ValueError):
                    m.convert(args)
                self.assertFalse(args.root.exists())

    def test_unknown_initial_value_is_not_filled_from_the_future(self):
        make_bag(self.root,"unknown_start")
        rows = list(m.frames(self.root,30,.15))
        self.assertTrue(all(frame is None for _,frame,_ in rows[:8]))
        self.assertTrue(all(frame is not None for _,frame,_ in rows[8:]))
        self.assertEqual(m.quality(options(self.root))["valid_grid_frames"],112)
        self.assertFalse(m.quality(options(self.root))["conversion_ready"])
        args = options(self.root)
        args.initial_gripper = .251
        self.assertTrue(m.quality(args)["conversion_ready"])
        self.assertEqual(m.quality(args)["valid_grid_frames"],120)

    def test_initial_pause_and_motion_survive_delayed_vr_topic_discovery(self):
        make_bag(self.root,"delayed_clutch")
        rows = list(m.frames(self.root,30,.15))
        self.assertEqual(len(rows),120)
        self.assertTrue(all(frame is not None for _,frame,_ in rows))
        q = m.quality(options(self.root))
        self.assertEqual(q["episode_start_bag_ns"],BASE_NS)
        self.assertEqual(q["initial_controller_state_frames"],30)
        self.assertEqual(q["startup_excluded_grid_frames"],{})
        self.assertTrue(q["conversion_ready"])
        # Leading idle frames come from measured state, not a future VR sample.
        for i in range(10):
            self.assertEqual(rows[i][1]["_phase"],"pause")
            np.testing.assert_allclose(rows[i][1]["action"][:9],rows[i][1]["observation.state"][6:])
        self.assertEqual(rows[11][1]["_phase"],"tracking")
        self.assertAlmostEqual(float(rows[11][1]["action"][0]),.8,places=6)

    def test_preview_and_wrong_frame_are_not_demonstrations(self):
        make_bag(self.root)
        latest = {topic:(ts,msg) for topic,ts,msg in m.events(self.root)}
        now = max(value[0] for value in latest.values())
        latest[m.STATUS][1].data = "PREVIEW"
        self.assertIsNone(m.sample(latest,now,150_000_000)[0])
        latest[m.STATUS][1].data = "IDLE"
        latest[m.ACTUAL][1].header.frame_id = "base_link"
        self.assertIsNone(m.sample(latest,now,150_000_000)[0])

    def test_delayed_clutch_during_confirmed_tracking_uses_live_target(self):
        make_bag(self.root,"tracking_jitter")
        q = m.quality(options(self.root))
        self.assertTrue(q["conversion_ready"])
        self.assertEqual(q["valid_grid_frames"],120)
        self.assertEqual(q["stale_clutch_tracking_frames"],2)
        rows = list(m.frames(self.root,30,.15))
        for _,frame,_ in rows:
            if frame["_stale_clutch_tracking"]:
                self.assertEqual(frame["_phase"],"tracking")
                self.assertAlmostEqual(float(frame["action"][0]),.8,places=6)
    def test_unselected_vr_gripper_cannot_override_selected_goal(self):
        make_bag(self.root, "ignored_vr_grip")
        rows = list(m.frames(self.root,30,.15))
        self.assertTrue(all(frame is not None for _,frame,_ in rows))
        for i in (50,51,100,119):
            self.assertAlmostEqual(float(rows[i][1]["action"][-1]), .8, places=6)

    def test_gripper_cache_retains_the_goal_without_republishing_control(self):
        g = GripperGoal()
        self.assertIsNone(decode_goal(g.payload(BASE_NS)))
        g.update("0.502",BASE_NS)
        first = decode_goal(g.payload(BASE_NS+10**9))
        later = decode_goal(g.payload(BASE_NS+60*10**9))
        self.assertEqual(first["g"],128/255)
        self.assertEqual(later["g"],first["g"])
        self.assertEqual(later["source_ros_ns"],BASE_NS)
        self.assertNotEqual(later["stamp_ns"],first["stamp_ns"])

    def test_delayed_released_button_needs_positive_idle_evidence(self):
        make_bag(self.root,"pause_jitter")
        q = m.quality(options(self.root))
        self.assertTrue(q["conversion_ready"])
        self.assertEqual(q["valid_grid_frames"],120)
        self.assertEqual(q["stale_clutch_pause_frames"],2)
        self.assertEqual(q["stale_clutch_tracking_frames"],0)
        for _,frame,_ in m.frames(self.root,30,.15):
            if frame["_stale_clutch_pause"]:
                self.assertEqual(frame["_phase"],"pause")
                np.testing.assert_allclose(frame["action"][:9],frame["observation.state"][6:])

    def test_short_servo_to_rtde_activation_transition_preserves_frame(self):
        make_bag(self.root,"rtde_start_transition")
        q = m.quality(options(self.root))
        self.assertTrue(q["conversion_ready"])
        self.assertEqual(q["valid_grid_frames"],120)
        self.assertEqual(q["controller_arming_frames"],1)
        rows = list(m.frames(self.root,30,.15))
        frame = rows[11][1]
        self.assertEqual(frame["_phase"],"reanchor")
        np.testing.assert_allclose(frame["action"][:9],frame["observation.state"][6:])
        self.assertEqual(rows[12][1]["_phase"],"tracking")


if __name__ == "__main__":
    unittest.main(verbosity=2)
