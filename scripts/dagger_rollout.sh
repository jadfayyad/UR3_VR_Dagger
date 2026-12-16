#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${POLICY_PATH:?Set POLICY_PATH to the pretrained_model directory}"
exec uv run --frozen python scripts/dagger_rollout.py \
  --policy "$POLICY_PATH" \
  --scheduler "${DIFFUSION_SCHEDULER:-DDIM}" \
  --steps "${DIFFUSION_STEPS:-30}" \
  --gripper-mode "${POLICY_GRIPPER_MODE:-continuous}" "$@"
