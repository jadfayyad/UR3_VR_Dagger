# Measured TCP action labels

This document describes how the action labels are built from the robot's **measured** tool (TCP) pose instead of the VR controller target, and how the measured gripper position was added to the state.

## v2: measured next-pose labels

**Files:** `scripts/actual_tcp_actions.py`, `scripts/relabel_actual_tcp.py`, `scripts/bag_dataset.py`, `scripts/convert_all_demos.py`, `scripts/train_actual_next.sh`

The v2 dataset has 25 episodes and 12,852 frames.

```text
observation[t] = images[t], joint angles q[t], measured_TCP[t]
action[t]      = measured_TCP[t + 1 frame] (xyz + first two rotation-matrix columns), gripper_goal[t]
```

- One frame at 30 fps is 33.3 ms. This is the horizon of the label, not a measured inference delay.
- The last measured pose is held at the end of an episode. Gripper commands are not shifted in time.
- Observations never contain future data.
- The older VR-target labels can still be reproduced.
- Old bags, datasets and checkpoints are kept. The relabelled dataset reuses the original video files through hard links.
- Normalisation statistics are recomputed, and a `relabel_provenance.json` file inside the dataset records how it was made.
- The same tool creates datasets with larger offsets (k = 4 or 8 frames, 133 ms or 267 ms); the final models use k = 8.

**Training of v2** (`train_actual_next.sh`): 10,000 steps, 20 training / 5 validation episodes, one final checkpoint.

## Offline checks

**Files:** `scripts/evaluate_policy_offline.py`, `scripts/diagnose_policy.py`

- An earlier VR-target model was checked offline on 100 recorded validation contexts. The mean first-position error against the VR labels was 5.87 cm with DDPM (100 steps) and 6.36 cm with DDIM (20 steps). This is a spot check, not a task success rate.
- The evaluator compares against two references:
  - `dataset_action`: the true labels of the dataset,
  - `actual_next`: a diagnostic reference based on the next measurement.
- A "hold current pose" baseline has a first-step error of about 1.1 mm on v2. A useful model must reproduce motion and progress, not just get a small error by copying the current pose.
- Reconstructed measured poses approximate TCP waypoints; closed-loop quality under MoveIt Servo needs separate testing.
- A gripper audit found no predicted gripper values above 0.5 on 88 recorded validation actions with an open gripper (DDIM, 20 steps).
- `diagnose_policy.py` reports the minimum, mean and maximum predicted gripper value live, without sending commands. PREVIEW and STOP never open the gripper automatically.

## v3: measured Robotiq gripper in the state

**Files:** `scripts/bag_dataset.py`, `scripts/gripper_feedback_schema.py`, `scripts/merge_gripper_v3.py`, `scripts/train_gripper_v3.sh`, `plugins/lerobot_robot_ur3/`

- New bags and traces include the gripper's own feedback: measured position, requested position, object detection and status.
- With v3 the state has **16 values**: the first 15 as before, plus the measured gripper closure at observation time.
- The gripper action is still the target command: on contact, the real fingers may not reach the target.
- The other feedback fields are stored in a sidecar file (`gripper_feedback.jsonl`); only the measured position enters the network state.
- Required: feedback no older than 0.25 s, status "active" and a valid flag.
- Without this option the older 15-value state is kept. Old bags without measured gripper position can't be turned into v3 by substituting the target, so v3 needs new recordings and new weights.
- On the robot, the plugin supports the 16-value state. The launcher and the diagnostic tool choose it automatically from the checkpoint's input size, and older 15-value models keep working.

## Rejected-command frames and disk space

**Files:** `scripts/bag_dataset.py`, `scripts/recording_guard.py`

- By default, any RTDE error makes an episode unusable.
- For reviewed demonstrations with corrections, an optional mode keeps frames with one known status only: "command rejected by the collision guard, release to re-arm". These frames get measured next-pose labels and explicit events in `conversion_events.jsonl`.
- Data gaps, stale data, other faults and abnormal recording ends are never accepted.
- Frames are never deleted and time is never stitched together. This mode is not allowed with VR-target labels.
- Manual and B-button recordings share one lease on the output folder.
- A disk reserve of 2 GiB is kept. When it's reached, the bag is finalised and marked with `stop_reason=low_disk_space`. The converter checks the reserve before it starts and while it writes images.

## Measurement checks and auxiliary VR flags

- **Required for measured-pose labels:** fresh camera images, joint angles, measured TCP, RTDE status and a known gripper command. For v3, fresh active gripper position feedback is required too.
- **Not required:** the VR trigger, the teleoperation and Servo activity flags, and the VR target. Delays in these auxiliary flags are stored as warnings.
- Measurements are never substituted or interpolated across gaps, and the maximum data age was not increased.
- RTDE faults still block an episode, except in the review mode for the known command rejection described above.
- Inspection checks the measured-pose labels by default, like conversion. The older VR-target labels can still be checked on request.
- Re-running the batch converter into the same folder skips finished datasets and retries previously rejected ones. Incomplete output folders are reported, not overwritten.
