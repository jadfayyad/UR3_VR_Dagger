#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dry_run=true
if [[ "${1:-}" == --execute ]]; then
  dry_run=false
  shift
fi
policy_path="${POLICY_PATH:-outputs/train/diffusion_ur3_gripper_49_run1/checkpoints/010000/pretrained_model}"
include_gripper_state="${GRIPPER_STATE_INPUT:-false}"
if [[ -z "${GRIPPER_STATE_INPUT+x}" && -f "$policy_path/config.json" ]]; then
  include_gripper_state=$(python3 - "$policy_path/config.json" <<'PYCONFIG'
import json,sys
n=json.load(open(sys.argv[1]))['input_features']['observation.state']['shape'][0]
if n not in (15,16):raise SystemExit(f'Unsupported observation.state dimension: {n}')
print('true' if n==16 else 'false')
PYCONFIG
)
fi
exec uv run --frozen lerobot-rollout \
  --strategy.type=base \
  --robot.type=ur3_ros \
  --robot.include_gripper_state="$include_gripper_state" \
  --robot.socket_path=data/ipc/ur3_policy.sock \
  --robot.dry_run="$dry_run" \
  --robot.gripper_mode="${POLICY_GRIPPER_MODE:-continuous}" \
  --policy.path="$policy_path" \
  --policy.noise_scheduler_type="${DIFFUSION_SCHEDULER:-DDIM}" \
  --policy.num_inference_steps="${DIFFUSION_STEPS:-30}" \
  --device=cuda --fps=30 --duration=240 \
  --return_to_initial_position=false --play_sounds=false "$@"
