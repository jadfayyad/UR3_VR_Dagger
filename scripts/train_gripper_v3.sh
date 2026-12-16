#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
train_root="${ACTUAL_DATASET_ROOT:-$PWD/data/lerobot/ur3_actual_gripper_v3}"
train_output="${ACTUAL_TRAIN_OUTPUT:-$PWD/outputs/train/diffusion_ur3_actual_gripper_v3}"
train_steps="${ACTUAL_TRAIN_STEPS:-10000}"
uv run --frozen python - "$train_root" "$train_output" "$train_steps" <<'PY'
import json,sys,shutil
from pathlib import Path
root,out,steps=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
if out.exists():raise SystemExit('Output exists; choose a new ACTUAL_TRAIN_OUTPUT')
if steps<1:raise SystemExit('ACTUAL_TRAIN_STEPS must be positive')
p=json.loads((root/'merge_provenance.json').read_text())
assert p['action_source']=='actual_next' and p['action_offset_frames']>=1
assert p['validated'] and p['state_schema']=='ur3_tcp_gripper_v3'
info=json.loads((root/'meta/info.json').read_text())
assert info['features']['observation.state']['shape']==[16]
assert info['features']['action']['shape']==[10]
# One final checkpoint is ~1.1 GiB for this architecture. Do not remove old runs.
if shutil.disk_usage(root).free<1.5*1024**3:raise SystemExit('Need at least 1.5 GiB free for final checkpoint')
print(f"Training measured TCP labels: offset={p['action_offset_frames']} frame(s), {p['action_offset_frames']/30:.4f}s; dataset={root}")
PY
# Native LeRobot holds out the final ceil(N * split) episodes per task.
# The merger places an explicit single-task holdout at the tail and records it.
train_eval_split=$(uv run --frozen python - "$train_root" <<'PYSPLIT'
import json,sys
from pathlib import Path
p=json.loads((Path(sys.argv[1])/'merge_provenance.json').read_text())
n=p['total_episodes']; v=len(p.get('validation_demos', []))
if v:
    assert p['validation_episode_indices']==list(range(n-v,n))
    assert len(p['train_demos'])==n-v
    print((v-0.5)/n)
else:
    print(0.2)
PYSPLIT
)
exec uv run --frozen lerobot-train \
  --dataset.repo_id=local/ur3-actual-gripper-v3 --dataset.root="$train_root" \
  --dataset.video_backend=pyav --dataset.eval_split="$train_eval_split" \
  --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
  --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 \
  '--policy.down_dims=[256,512,1024]' '--policy.resize_shape=[240,320]' \
  --policy.do_mask_loss_for_padding=true --accelerator.mixed_precision=bf16 \
  --batch_size=16 --num_workers=4 --log_freq=25 --env_eval_freq=0 \
  --trackio.enable=true --trackio.project=ur3-diffusion \
  --seed=42 --steps="$train_steps" --eval_steps=250 --max_eval_samples=128 \
  --save_freq=2000 --output_dir="$train_output" --job_name=diffusion_ur3_actual_gripper_v3 "$@"
