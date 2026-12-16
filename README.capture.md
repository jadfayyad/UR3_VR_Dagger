# Cameras and ordinary demonstrations

This document describes how demonstrations are recorded and converted into LeRobot datasets. Motion control uses the RTDE backend of the separate teleoperation repository; recording needs working motion and measured gripper feedback.

## Recording

**Files:** `scripts/record_toggle.py`, `scripts/record_episode.py`, `scripts/recording_guard.py`, `config/recording.json`

- The task text of a series is stored in `config/recording.json` and saved with every episode.
- The right **B** button on the VR controller starts and stops a recording (READY → RECORDING → IDLE). The **A** button latches the gripper; B only controls recording.
- Normal pauses and gripper actions while the operator's trigger is released are kept in the recording.
- Only one recorder can run at a time; `recording_guard.py` enforces this with a shared lock.
- New bags are stored as `demoN` with `collection_mode=demonstration`.
- A manual recording mode, which records without the B button, also exists in `scripts/capture.sh`.

## Cameras

**Files:** `scripts/ros_cameras.py`, `scripts/camera_preview.py`, `config/cameras.env`

- **Wrist camera:** Logitech C930e.
- **External camera:** the RGB stream of an Intel RealSense D435.
- Devices are addressed by stable USB paths in `config/cameras.env`. The RealSense RGB stream is selected by its USB interface, because the first video device of the RealSense can be the depth stream.
- Raw RGB from both cameras takes about 3–3.3 GB per minute.
- Camera timestamps in ROS are the time an image was received, not the exposure time; the cameras aren't hardware-synchronised.
- DDS settings are taken from the running teleoperation stack (`config/fastdds-udp.xml`).
- The pre-recording check waits for live cameras, robot feedback and gripper status. An unknown gripper goal is never replaced by an assumed "open" value.

## Conversion

**Files:** `scripts/convert_dataset.py`, `scripts/bag_dataset.py`, `scripts/convert_all_demos.py`

- Frames recorded under POLICY control, mixed sources or unknown sources are never included as expert demonstrations.
- An old recording without source information needs an explicit "demonstration" selection after independent review. A recording that contains POLICY frames can't be forced through this way.
- The inspection mode only reports and never writes a dataset.
- Batch conversion processes all `demoN` bags and writes a report and per-bag logs. Existing complete outputs and incomplete outputs are never overwritten.

**Data format of the converted episodes**

| Field | Contents |
|---|---|
| `observation.state` (16) | 6 joint angles, measured TCP position (3) and rotation (6-D), measured gripper closure (1) |
| `action` (10) | Next measured TCP pose (3 + 6) and the gripper command held at the current time (1) |
| Images | Wrist and external RGB, 640×480 |

- Frame rate 30 fps, action offset of 1 frame, maximum data age 0.15 s.
- Measured gripper feedback is required.
- The commanded gripper position and the measured gripper position are different quantities and are not interchangeable.
- The detailed gripper feedback fields are stored in a sidecar file.

The older converters `convert_all_demos.py` and `bag_dataset.py` are kept with their original behaviour. They also never turn mixed bags into demonstrations.
