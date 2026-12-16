# DAgger: policy runs, manual corrections and confirmed pauses

This document describes how corrections are recorded during a policy run and which frames count as expert data. Ordinary demonstration recording is a separate scenario. The model is trained offline, never while it is controlling the robot.

## Session

**Files:** `scripts/dagger_rollout.py`, `scripts/ros_dagger_bridge.py`, `scripts/dagger_state.py`, `scripts/record_toggle.py`

- The policy runner and the B-button recorder run side by side. A recording goes from READY to RECORDING when B is pressed, and the policy is then started.
- In the runner the operator switches between **POLICY**, **VR** (takeover) and **STOP**.
- After switching to VR, the operator re-engages the controller trigger to anchor the hand to the arm.
- While the trigger is released, the operator can still operate the gripper. Such a **confirmed pause** also counts as a correction.
- Control returns to the model only when POLICY is chosen explicitly. The B button does not stop motion, and the trigger neither ends the bag nor returns control to POLICY.
- The whole attempt is saved as one bag with `collection_mode=dagger`.
- Two B-button recorders can never run at the same time; a shared file lock enforces this.

## Data provenance

- `episode.json` with `collection_mode=dagger` marks a mixed attempt, not an expert dataset.
- The control status records the active mode, the control source, the epoch (switch counter), the owner and a timestamp.
- The DAgger status records:
  - the session, phase and intervention number,
  - the expected epoch,
  - the expert-motion and expert-pause flags,
  - the checkpoint, policy configuration and execute flag.
- "Expert" means a confirmed motion **or** a confirmed pause. It's not a label of task success.

**Rules for expert frames**

| | Conditions |
|---|---|
| Expert motion | Human VR control within one confirmed epoch, execution on, a fresh trigger release after the switch, the clutch/mux/Servo chain active, RTDE tracking |
| Expert pause | Human VR control in the same epoch, a fresh trigger release after the switch, the clutch/mux/Servo chain inactive, RTDE idle or ready-released |

- Missing status flags are not treated as "false": a pause needs fresh flags.
- Faults, mode switches, STOP and preview frames are never expert data.
- Motion or a pause alone doesn't change the session or intervention number.

## Export

**Files:** `scripts/export_dagger.py`, `scripts/convert_dataset.py`

- On export, every source is checked again using the latest values available at each moment, timestamps and the epoch.
- For older bags (status schema 1), pauses are reconstructed only from confirmed human VR control plus a trigger release received after the current takeover began. A VR mode label alone is not enough.
- Ordinary sensor and feedback checks also apply to pauses.
- A fault, stale or missing data, or a change of session, intervention or epoch always ends a window. Labels are never built across such a break.
- Defaults: 30 fps, maximum data age 0.15 s, minimum window length 16 frames. The older motion-only selection can still be used.
- The output contains one episode per accepted window plus a manifest (`dagger_export.json`) listing complete windows, the reasons for exclusions, the selector version and the pause policy. Episode numbers in the export are not the original `demoN` numbers.

**Data format inside a window** — the same as ordinary demonstrations:
- state with 16 values, action with 10 values, two RGB cameras;
- the pose label is the measured next pose (offset 1), and the last pose is held at the end of a window, never taken from the next source;
- the gripper label is the requested command at the current time, and the measured gripper position is part of the state;
- sidecar files keep the source and the gripper feedback.

POLICY actions are never expert labels, and a mixed source can't be forced through as a demonstration.

Pauses can contain useful gripper opening, but also manual waiting or resetting of the scene. The exporter checks origin and integrity, not usefulness, so the operator reviews the actions before they are used for training.

## Aggregation

**File:** `scripts/merge_dagger.py`

- A new dataset is built from a fixed set of demonstrations plus reviewed correction exports.
- Some complete attempts can be kept aside to evaluate recovery behaviour.
- The explicit validation episodes stay at the end of the dataset. No new recovery holdout is created automatically.
- In the next round, the base dataset can already contain earlier corrections.
- When bags are re-exported with pauses, the new export replaces their old motion-only windows instead of being added on top, so data is never duplicated.
- Original datasets, bags and weights are never overwritten.
