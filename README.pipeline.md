# vr-dagger: UR3 demonstrations and policy corrections

This part of the project covers everything between the robot and the trained model: cameras, ROS 2 bags, source-aware conversion to LeRobot, Diffusion Policy training, and running a model with VR takeovers. Low-level control of the UR3 and the Robotiq gripper lives in a separate lab repository (the teleoperation backend). The model talks to it through a ROS bridge over a local Unix socket.

## Stages and the files behind them

| Stage | What it does | Files |
|---|---|---|
| Manual control | The operator drives the arm in VR | Teleoperation backend (separate repository) |
| Policy run and corrections | The policy drives; the operator can switch to VR control or STOP at any time | `scripts/dagger_rollout.py`, `scripts/ros_dagger_bridge.py`, `scripts/ros_policy_bridge.py` |
| Recording demonstrations | B-button recording of full VR demonstrations | `scripts/record_toggle.py`, `scripts/record_episode.py` |
| Recording mixed attempts | Recording of a policy run that includes human corrections | `scripts/record_toggle.py`, `scripts/ros_dagger_bridge.py` |
| Selecting training frames | Inspection and conversion of bags, with the expert frames selected by their source | `scripts/convert_dataset.py`, `scripts/export_dagger.py` |
| Aggregation | Merging demonstrations and corrections into one dataset | `scripts/merge_gripper_v3.py`, `scripts/merge_dagger.py` |
| Training | Diffusion Policy training on a chosen dataset | `scripts/train_gripper_v3.sh`, `scripts/train_diffusion.sh` |

`scripts/workflow.sh` is the single entry point that routes to all of these stages.

## Configuration

`config/workflow.env` holds the default sampler, number of denoising steps and gripper settings. Command-line options override environment variables, which override the config file. The model checkpoint is always chosen explicitly. The policy runner and the DAgger runner share one keyboard runner. Neither of them starts recording or selects POLICY mode on its own; without the execute option they only preview.

## Data provenance rules

- Every new bag records its `collection_mode` (demonstration or DAgger).
- The control status stores the active mode and a switch counter (epoch).
- The DAgger status separates **expert motion** (the operator moving the arm) from **expert pause** (the operator confirmed in control but not moving).
- Frames recorded under POLICY control never become expert data automatically.
- A mixed bag can't be converted with the ordinary demonstration rule.

Raw bags and existing datasets are never overwritten. By default, the new conversion keeps confirmed VR pauses, and the older motion-only selection is still available. Re-exported corrections go to a new folder, so the same corrections are never added twice.

## Detailed documentation

- [Recording and data](README.capture.md)
- [Inference, gripper filter and diagnostics](README.inference.md)
- [DAgger, VR pauses and aggregation](README.dagger.md)
- [Measured future-TCP labels](README.actual_tcp.md)
