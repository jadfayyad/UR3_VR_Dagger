# Inference and diagnostics

This document describes how a trained policy is executed on the robot. The model runs on the host machine and the ROS bridge runs in Docker, so the training environment doesn't need ROS Python packages.

## Policy runner

**Files:** `scripts/dagger_rollout.py`, `scripts/dagger_rollout.sh`, `scripts/ros_dagger_bridge.py`, `plugins/lerobot_robot_ur3/`

- The shared runner loads and warms up the model once, then waits for keyboard commands: **POLICY**, **VR** (operator takeover), **STOP** and quit.
- Without the execute option it only previews predictions, and no key switches the physical control mode.
- The runner never trains the model. Recording of corrections is handled by a separate B-button recorder (see `README.dagger.md`).

## Settings

**File:** `config/workflow.env`

- **Sampler:** DDIM with 30 denoising steps by default (DDPM is also supported). Fewer steps change speed and the sampled actions, not the trained weights.
- **Gripper mode:** continuous, or a **hysteresis filter**.
- **Hysteresis filter:**
  - A value at or below the "open" threshold opens the gripper.
  - A value at or above the "close" threshold closes it.
  - In between, the previous command is kept.
  - Thresholds satisfy 0 ≤ open < close ≤ 1; defaults are 0.3 / 0.5.
- The filter is initialised from the last *requested* gripper position, not from the measured one, which can stop early on contact.
- The filter acts only at inference time. It doesn't change grip force, weights or labels, and its thresholds have to be checked for each model.
- Settings are read once when a process starts.

## Logged prediction data

The bridge publishes each prediction with:
- the gripper filter's input, output and thresholds (when the filter is on),
- the measured gripper state and the observation age,
- the raw and the safety-limited target pose.

The gripper input here is the gripper component of the action after the policy's standard post-processing. It's not the network's internal normalised output and not the whole future action chunk.

## Trace

**File:** `scripts/policy_trace.py`

- A passive recorder started alongside a run. It stores events as JSONL, a summary, metadata and sampled JPEG frames.
- It never stops or commands the model.
- An ordinary trace does not store the checkpoint path; a DAgger bag stores it in its DAgger status.

## Legacy autonomous runner

**Files:** `scripts/rollout.sh`, `scripts/ros_policy_bridge.py`, `plugins/lerobot_robot_ur3/`

- The older autonomous runner, which runs without DAgger switching, is kept unchanged. It uses its own socket and runs as a dry run unless execution is explicitly enabled.
- It selects the gripper mode from an environment variable and uses differently named threshold options from the shared runner.

## Safety behaviour

- After a fault, the reported reason must be fixed; watchdogs and limits are not raised to work around it.
- A change of control epoch resets the model's context and action queue, and quitting or disconnecting never resumes an old policy run.
- The software STOP does not release a hardware stop and does not replace the physical release-and-rearm step.
- Every policy target is limited to at most 3 cm and 10° per step by the backend's command multiplexer; `protocol.py` computes the same limit for diagnostics without changing the raw prediction.
