#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
train_root="${ACTUAL_DATASET_ROOT:-$PWD/data/lerobot/ur3_actual_next_v2}"
train_output="${ACTUAL_TRAIN_OUTPUT:-$PWD/outputs/train/diffusion_ur3_actual_next_v2}"
train_steps="${ACTUAL_TRAIN_STEPS:-10000}"
uv run --frozen python - "$train_root" "$train_output" "$train_steps" <<'PY'
import json,sys,shutil
from pathlib import Path
root,out,steps=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
if out.exists():raise SystemExit('Output exists; choose a new ACTUAL_TRAIN_OUTPUT')
if steps<1:raise SystemExit('ACTUAL_TRAIN_STEPS must be positive')
p=json.loads((root/'relabel_provenance.json').read_text())
assert p['action_source']=='actual_next' and p['action_offset_frames']>=1
assert p['outside_current_workspace']==0
# One final checkpoint is ~1.1 GiB for this architecture. Do not remove old runs.
if shutil.disk_usage(root).free<1.5*1024**3:raise SystemExit('Need at least 1.5 GiB free for final checkpoint')
print(f"Training measured TCP labels: offset={p['action_offset_frames']} frame(s), {p['action_offset_s']:.4f}s; dataset={root}")
PY
exec uv run --frozen lerobot-train \
  --dataset.repo_id=local/ur3-actual-next-v2 --dataset.root="$train_root" \
  --dataset.video_backend=pyav --dataset.eval_split=0.2 \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 \
  '--policy.down_dims=[256,512,1024]' '--policy.resize_shape=[240,320]' \
  --policy.do_mask_loss_for_padding=true --accelerator.mixed_precision=bf16 \
  --batch_size=16 --num_workers=4 --log_freq=25 --env_eval_freq=0 \
  --trackio.enable=true --trackio.project=ur3-diffusion \
  --seed=42 --steps="$train_steps" --eval_steps=250 --max_eval_samples=128 \
  --save_freq="$train_steps" --output_dir="$train_output" --job_name=diffusion_ur3_actual_next_v2 "$@"
