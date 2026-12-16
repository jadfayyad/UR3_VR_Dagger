

## 1. Setup
A UR3 arm with a Robotiq gripper must pick a blue ball, bring it to a goal, and place it on a tube. The controller is a diffusion policy. Its inputs are two camera images (external and wrist) and the robot state; it outputs a sequence of future gripper poses and gripper commands.

The policy is trained by imitation learning from human demonstrations recorded in VR with a Meta Quest. Plain imitation learning (behaviour cloning) suffers from compounding errors: once the policy drifts into a state that no demonstration covered, it doesn't know how to recover.

**DAgger** (Dataset Aggregation, Ross et al., 2011) addresses this. It runs the current policy, lets the expert label the states the policy actually visits, adds those labels to the dataset and retrains.

## 2. Method

### 2.1 Pipeline

```
VR teleoperation ──► ROS 2 bag ──► LeRobot episode ──► merged dataset ──► action relabel ──► diffusion training ──► robot evaluation
  (demo or           (cameras,      (convert,           (demos +           (look-ahead         (LeRobot,           (POLICY / VR / STOP
   correction)        poses,         per-window          corrections,       k frames)           10k steps)          switching)
                      gripper)       episodes)           fixed val. set)
```

| Step | What happens | Code |
|---|---|---|
| Record | Each episode is one ROS 2 bag: both cameras (640×480, 30 fps), joint states, measured TCP pose, gripper, control mode | `scripts/record_episode.py`, `record_toggle.py`, `recording_guard.py`, `ros_cameras.py` |
| Convert | Bag → LeRobot episode. A **demonstration** becomes one episode. For a **correction**, only the windows where the operator controls the arm in VR are kept, and each window becomes its own episode | `scripts/convert_dataset.py`, `export_dagger.py`, `dagger_state.py` |
| Merge | Demonstrations + corrections → one dataset, with the same 5 validation demonstrations in every dataset | `scripts/merge_dagger.py` |
| Relabel | The action label is the **measured** gripper pose *k* frames later; *k* = 8 (267 ms) is used for all final models | `scripts/relabel_actual_tcp.py` |
| Train | LeRobot diffusion policy: 10,000 steps, batch 16, seed 42, about 12 min on an RTX 4090 | `scripts/train_diffusion.sh`, `scripts/train_gripper_v3.sh` |
| Run / correct | The policy runs on the robot. The operator can switch at any time between POLICY, VR (take over) and STOP. A safety layer clips each policy target to 3 cm / 10° | `scripts/dagger_rollout.py`, `ros_dagger_bridge.py` |
| Evaluate | Offline action error on validation episodes; on the robot, success per phase (pick, bring, place) | `scripts/evaluate_policy_offline.py`, `analysis/compare_policies_offline.py` |

**State and action format:**
- **Action:** TCP position (xyz), rotation as 6-D (two rotation-matrix columns) and gripper closure, 10 values.
- **State:** TCP pose plus measured gripper state, 16 values.

### 2.2 Targeted corrections

Classic DAgger has the expert watch every full policy run. In our first experiment this meant **1,596 s of operator presence for 347 s of actual correction**.

**Our protocol:**
1. **Observe.** Run the current policy **3 times** and see in which phase and in which direction it fails.
2. **Record only that part.** Bring the arm to the failure situation and record a short VR correction of exactly that segment.
3. **Retrain and repeat.**

| Round | Failure observed | What was corrected |
|---|---|---|
| c1 | The grasp missed or was unstable | Approach and grasp of the ball |
| c2 | The ball was not set on the tube | Final approach and release on the tube |

## 3. Results

**Experiment 2** used the fast demonstrations, the same settings for every model, 4 fixed start positions and 5 trials each. The values are positions where the phase succeeded.

| Model | Pick | Bring | Place | **All 3 phases** | Operator hands-on time |
|---|---|---|---|---|---|
| 35 demos (35d) | 1/4 | 4/4 | 0/4 | **0/4** | 313 s |
| 35d + 14 demos | 1/4 | 4/4 | 3/4 | **1/4** | 444 s |
| 35d + 30 demos | 4/4 | 4/4 | 1/4 | **1/4** | 585 s |
| 35d + c1 (pick corrections) | 4/4 | 4/4 | 2/4 | **2/4** | 360 s |
| **35d + c1 + c2** | 4/4 | 4/4 | **4/4** | **4/4** | **376 s** |

- **Each targeted round fixed exactly the phase it targeted.**
- **Two rounds of corrections took 63 s of hands-on time** (about 243 s including the observation runs) and solved all positions. **30 extra demonstrations (272 s)** reached only 1/4.

**Experiment 1** used classic full-episode DAgger, normal-pace demos and 13–14 trials per model.
- Demonstrations-only models reached **0–2 successes**.
- DAgger reached **6/14 after 2 rounds** (p = 0.016 vs the baseline, Fisher's exact test) and **11/13 after 3 rounds**.
- The 11/13 is confounded with an action-offset change; see the report.

The full analysis, limitations and timings are in `reports/`.

## 4. Repository contents

The repository holds the code, configuration and reports of the study. Each file is described below.

**Not included because of size:** the raw bags (about 280 GB), the converted datasets (15 GB) and the trained models (1.1 GB per diffusion checkpoint).

**Not included at all:** the ROS 2 control backend (MoveIt Servo + RTDE) and the Unity VR app. They are separate lab repositories.

### 4.1 Recording (robot → ROS 2 bags)

| File | Contents |
|---|---|
| `scripts/ros_cameras.py` | Two independent V4L2 capture loops (wrist and external camera, 640×480, 30 fps) that publish the images to ROS 2. Runs in the ROS Humble Python, not in the training environment. |
| `scripts/camera_preview.py` | Small live preview of the USB cameras, used to check that the right device is selected. |
| `scripts/record_episode.py` | Records one episode as a ROS 2 bag: both cameras, joint states, measured TCP pose, gripper and control mode. It only records; it never sends commands or changes robot parameters. |
| `scripts/record_toggle.py` | Recording service started and stopped by the right **B** button on the VR controller. It reacts to events only and never commands the hardware. |
| `scripts/recording_guard.py` | Shared lock and disk-space guard, so that only one recorder runs at a time and a bag is closed cleanly when free disk space runs low. |
| `scripts/capture_gripper.py` | Passive tracking of the requested gripper goal, usable both from ROS and offline. |
| `scripts/gripper_feedback_schema.py` | The format of the measured gripper feedback (position, requested position, object detection, status), shared by the ROS bridge and the converter. |
| `scripts/capture.sh` | Shell entry point for the capture containers: cameras, recorders, policy and DAgger bridges, trace and status checks. |
| `compose.capture.yaml`, `docker/Dockerfile.capture`, `docker/Dockerfile.capture.dockerignore` | The Docker image (ROS 2 Humble + OpenCV + rosbag2) and services in which the cameras, recorders and ROS bridges run. |

### 4.2 Conversion (bags → LeRobot datasets)

| File | Contents |
|---|---|
| `scripts/convert_dataset.py` | Unified, source-aware converter. A demonstration becomes one LeRobot episode. In a correction, only the windows under confirmed human VR control become episodes; POLICY or unknown segments are never used as expert labels. |
| `scripts/bag_dataset.py` | Lower-level reader of a raw bag: time alignment of all streams on a 30 Hz grid, quality checks (stale or missing data, faults) and writing of LeRobot frames. |
| `scripts/convert_all_demos.py` | Older batch converter that turns every `demoN` bag into its own dataset. |
| `scripts/export_dagger.py` | Extracts the expert windows (confirmed human motion and confirmed pauses) from a mixed DAgger bag and writes a manifest of what was kept and why the rest was excluded. |
| `scripts/dagger_state.py` | The DAgger session state machine (paused, switching, policy, human), with no ROS, network or model dependencies. |
| `scripts/actual_tcp_actions.py` | Builds the action labels from the **measured** future TCP pose; the gripper label stays the command given at the observation time. |
| `scripts/relabel_actual_tcp.py` | Creates a new dataset whose action labels are the measured TCP pose *k* frames later (k = 1, 4 or 8). Videos are reused, not copied. |

### 4.3 Datasets (merging)

| File | Contents |
|---|---|
| `scripts/merge_gripper_v3.py` | Merges validated demonstration episodes into one dataset with the 16-value state (including measured gripper closure). |
| `scripts/merge_dagger.py` | Builds a new training dataset from a fixed set of demonstrations plus exported human corrections, keeping the same validation demonstrations. |

### 4.4 Training

| File | Contents |
|---|---|
| `scripts/train_diffusion.sh` | Training of the LeRobot Diffusion Policy: 2 observation frames, 16-step action horizon, 8 executed actions, U-Net channels 256/512/1024, images resized to 240×320, batch 16, seed 42, a short smoke test first. |
| `scripts/train_gripper_v3.sh` | Same training for the final data format (16-value state, 10-value action, measured-TCP labels). It checks the dataset's provenance and shapes before training. |
| `scripts/train_actual_next.sh` | Training script of the earlier measured-TCP dataset version (v2, 15-value state). |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python 3.12 environment: LeRobot (diffusion extras), PyTorch 2.10, torchvision, torchcodec, rosbags. |

### 4.5 Running the policy on the robot and recording corrections

| File | Contents |
|---|---|
| `plugins/lerobot_robot_ur3/` | LeRobot robot plugin for the UR3. `robot.py` is the LeRobot hardware interface; every command goes through the ROS bridge. `protocol.py` is the bounded JSON + binary image message format, plus a preview of the safety limit (3 cm / 10° per step) that the backend's command multiplexer applies. `gripper.py` is an optional hysteresis filter for the policy's gripper command. |
| `scripts/ros_policy_bridge.py` | ROS side of the bridge between the policy process and the robot. Sends observations to the policy and passes its targets on; execution must be enabled explicitly. |
| `scripts/ros_dagger_bridge.py` | ROS coordinator for DAgger sessions: switches control between POLICY, VR and STOP, confirms each switch and publishes the DAgger status recorded in the bag. |
| `scripts/dagger_rollout.py` | Keyboard runner for a diffusion policy with DAgger switching (POLICY, VR takeover, STOP, quit). Loads the model once. |
| `scripts/rollout.sh`, `scripts/dagger_rollout.sh` | Shell wrappers that start a policy run with the chosen checkpoint, sampler (DDIM, 30 steps by default) and gripper mode. Without the execute flag they only preview. |
| `scripts/workflow.sh` | Single entry point that routes to the steps above (cameras, VR, recording, conversion, merging, training, trace). |

### 4.6 Evaluation and analysis

| File | Contents |
|---|---|
| `scripts/evaluate_policy_offline.py` | Offline accuracy check: samples policy actions on recorded validation frames and compares them with the labels, plus a "hold current pose" baseline. No robot or ROS needed. |
| `scripts/diagnose_policy.py` | Read-only live check of a policy's predictions on the robot's current observations; it never sends an action. |
| `scripts/policy_trace.py` | Passive recorder of a policy run: telemetry as JSONL and sampled camera frames. It never publishes commands. |
| `analysis/compare_policies_offline.py` | Offline comparison of diffusion policy checkpoints on the same held-out validation episodes. |
| `analysis/operator_time.py` | Measures the operator's hands-on time from the recorded bags (the time the arm is actually moved in VR). |
| `analysis/bag_to_labeled_video.py` | Turns a bag into videos: external and wrist cameras side by side with the current control mode (POLICY / VR) written on the frame, plus each camera alone. |

### 4.7 Configuration

| File | Contents |
|---|---|
| `config/cameras.env` | Fixed USB device paths of the two cameras (Logitech C930e on the wrist, RealSense D435 RGB as the external camera). |
| `config/recording.json` | The task text stored with every recording: "pick blue ball and place on the tube". |
| `config/workflow.env` | Default inference settings: DDIM with 30 steps, gripper hysteresis with open/close thresholds 0.3 / 0.5. |
| `config/fastdds-udp.xml` | ROS 2 DDS transport settings (UDP buffers) for the camera streams. |
| `.gitignore` | Excludes the environment, caches, data and training outputs. |

### 4.8 Reports

| File | Contents |
|---|---|
| `reports/1_study_summary_5_12.md` | Summary of the whole study up to 5 Dec: setup, all trained models, problems and fixes, time spent and results. |
| `reports/effectiveness_analysis_5_12.md` | Demonstrations vs classic DAgger corrections: success rates, statistics and operator effort. |
| `reports/2_targeted_corrections_7_12.md` | Second part of the study: targeted corrections on the fast demonstrations, with results and operator times. |
| `reports/robot_results.ods` | The robot evaluation sheet with the per-position results of every model. |

### 4.9 Tests

All tests run without the robot. Except `integration_buttons_ros.py`, they also need no ROS runtime or Docker.

| File | Contents |
|---|---|
| `tests/synthetic_capture.py` | Integration checks on real serialized ROS 2 bags built in the test. |
| `tests/test_unified_conversion.py` | Source-aware conversion of demonstrations, corrections and pauses. |
| `tests/test_actual_tcp_actions.py`, `tests/test_actual_tcp_conversion.py` | Measured future-TCP action labels and their conversion. |
| `tests/test_measured_validation.py`, `tests/test_rejected_motion_labels.py` | Rejection of stale or missing measurements and handling of rejected-command frames. |
| `tests/test_gripper_feedback_dataset.py` | Measured gripper state in the dataset. |
| `tests/test_dagger_state.py`, `tests/test_dagger_export.py`, `tests/test_dagger_merge.py` | DAgger state machine, export of expert windows and merging with demonstrations. |
| `tests/test_policy_protocol.py`, `tests/test_policy_gripper.py` | Bridge message format, safety limits and gripper hysteresis. |
| `tests/test_record_toggle.py`, `tests/test_recording_guard.py`, `tests/test_capture_button_selection.py` | B-button recording, recorder lock and disk guard, and button routing. |
| `tests/test_workflow_cli.py` | The workflow entry point against fake services. |
| `tests/integration_buttons_ros.py` | Button-recording check inside an isolated ROS container, never on the robot's network. |

## 5. Detailed documentation

| File | Topic |
|---|---|
| `README.pipeline.md` | Overview of the whole pipeline and how the parts connect |
| `README.capture.md` | Cameras, recording of demonstrations and conversion to LeRobot |
| `README.dagger.md` | DAgger sessions, which frames count as expert corrections, export and merging |
| `README.actual_tcp.md` | The measured-TCP action labels and the 16-value state format |
| `README.inference.md` | Running a trained policy: bridge, sampler, gripper filter and trace |

## 6. Contribution

Our contribution to this project:

- **Diffusion policy training code**: the code that trains the diffusion policy (see section 4.4).
- **VR + policy code for DAgger**: the code that runs the policy on the robot and lets the operator take over in VR to record DAgger corrections (`scripts/dagger_rollout.py`, `scripts/ros_dagger_bridge.py`, see section 4.5).
- **Demos, tests and recordings**: we recorded demos, ran the trained policy on the UR3 and recorded the test runs.
- **Results and reports**: the results and reports from this work (see section 3 and `reports/`).
