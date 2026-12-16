#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
mkdir -p outputs/train/logs
TRAIN_ARGS=(
  --dataset.repo_id=local/ur3-all
  --dataset.root="$PWD/data/lerobot/ur3_all"
  --dataset.video_backend=pyav
  --dataset.eval_split=0.2
  --policy.type=diffusion
  --policy.device=cuda
  --policy.push_to_hub=false
  --policy.n_obs_steps=2
  --policy.horizon=16
  --policy.n_action_steps=8
  '--policy.down_dims=[256,512,1024]'
  '--policy.resize_shape=[240,320]'
  --policy.do_mask_loss_for_padding=true
  --accelerator.mixed_precision=bf16
  --batch_size=16
  --num_workers=4
  --log_freq=25
  --env_eval_freq=0
  --trackio.enable=true
  --trackio.project=ur3-diffusion
  --seed=42
)
echo "$(date --iso-8601=seconds) Starting 100-step smoke test"
uv run --frozen lerobot-train "${TRAIN_ARGS[@]}" \
  --steps=100 --eval_steps=50 --max_eval_samples=64 --save_freq=100 \
  --output_dir=outputs/train/diffusion_ur3_smoke --job_name=diffusion_ur3_smoke \
  > outputs/train/logs/diffusion_ur3_smoke.log 2>&1
SAVE_FREQ=$(uv run --frozen python - <<'PY'
from pathlib import Path
import shutil
base=Path('outputs/train/diffusion_ur3_smoke/checkpoints')
sizes=[sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink())
       for p in base.iterdir() if p.is_dir() and not p.is_symlink()]
size=max(sizes,default=0)
if not size:
    raise SystemExit('Smoke checkpoint missing; refusing to launch main training')
free=shutil.disk_usage(base).free
budget=free-2*1024**3
for freq in (500,1000,1500,3000):
    if size*(3000//freq+0.25) <= budget:
        print(freq)
        break
else:
    raise SystemExit(f'Insufficient disk: free={free/1024**3:.2f}GiB checkpoint={size/1024**3:.2f}GiB')
PY
)
echo "$(date --iso-8601=seconds) Smoke passed; starting 3000 steps, save_freq=$SAVE_FREQ"
uv run --frozen lerobot-train "${TRAIN_ARGS[@]}" \
  --steps=3000 --eval_steps=250 --save_freq="$SAVE_FREQ" \
  --output_dir=outputs/train/diffusion_ur3_v1 --job_name=diffusion_ur3_v1 \
  > outputs/train/logs/diffusion_ur3_v1.log 2>&1
echo "$(date --iso-8601=seconds) Main training completed"
