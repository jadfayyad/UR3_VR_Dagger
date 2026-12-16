"""Offline comparison of diffusion policy checkpoints on the held-out validation episodes.

Feeds recorded camera images + state from the validation episodes into each policy and measures how far
the predicted actions are from what the operator actually commanded. No ROS, no robot.

Run from ~/Kosenkov/vr-dagger:
  uv run --frozen python ~/Kosenkov/ur3-vr-teleoperation/tmp/compare_policies_offline.py \
      --root data/lerobot/ur3_clean_table_v5 --policy PATH1 PATH2 ...
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot_robot_ur3.protocol import rotation6d_to_quaternion

H = 8  # compare the first 8 predicted steps (what diffusion executes per inference)


def angle_deg(a, b):
    qa, qb = rotation6d_to_quaternion(list(map(float, a))), rotation6d_to_quaternion(list(map(float, b)))
    return math.degrees(2 * math.acos(min(1.0, abs(sum(x * y for x, y in zip(qa, qb))))))


def short_name(path):
    p = Path(path).resolve()
    return f"{p.parents[2].name}@{p.parent.name}"  # run_name@checkpoint


def evaluate(policy_path, root, repo_id, val_eps, stride, states, actions, bounds):
    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.device = "cuda"
    policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg).cuda().eval()
    if cfg.type == "diffusion":  # same sampler as the robot runner
        from diffusers import DDIMScheduler
        policy.diffusion.noise_scheduler = DDIMScheduler.from_config(policy.diffusion.noise_scheduler.config)
        policy.diffusion.num_inference_steps = 30
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=policy_path,
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    ds = LeRobotDataset(repo_id, root=root,
                        delta_timestamps=resolve_delta_timestamps(cfg, meta), video_backend="pyav")
    pos1, posH, angH, grip, grip_ok, hold, ms = [], [], [], [], [], [], []
    with torch.inference_mode():
        for ep in val_eps:
            start, end = bounds[ep]
            for frame in range(2, end - start - 2, stride):
                index = start + frame
                sample = ds[index]
                assert int(sample["index"]) == index, "dataset index mismatch"
                obs = {k: v.unsqueeze(0) for k, v in sample.items()
                       if k.startswith("observation.") and not k.endswith("_is_pad")}
                obs["task"] = [sample["task"]]
                policy.reset()
                torch.manual_seed(42 + index)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                pred = post(policy.predict_action_chunk(pre(obs)))
                torch.cuda.synchronize(); ms.append((time.perf_counter() - t0) * 1000)
                pred = pred.squeeze(0).float().cpu().numpy()[:H, :10]
                gt = actions[np.minimum(index + np.arange(len(pred)), end - 1)]
                err = np.linalg.norm(pred[:, :3] - gt[:, :3], axis=1) * 100
                pos1.append(err[0]); posH.extend(err)
                angH.extend(angle_deg(a[3:9], b[3:9]) for a, b in zip(pred, gt))
                grip.extend(np.abs(pred[:, 9] - gt[:, 9]))
                grip_ok.extend((pred[:, 9] > 0.5) == (gt[:, 9] > 0.5))
                hold.extend(np.linalg.norm(gt[:, :3] - states[index, 6:9], axis=1) * 100)
    del policy
    torch.cuda.empty_cache()
    return {"contexts": len(pos1), "pos_first_cm": float(np.mean(pos1)), "pos_chunk_cm": float(np.mean(posH)),
            "pos_chunk_median_cm": float(np.median(posH)), "angle_chunk_deg": float(np.mean(angH)),
            "gripper_mae": float(np.mean(grip)), "gripper_state_acc": float(np.mean(grip_ok)),
            "hold_baseline_cm": float(np.mean(hold)), "inference_ms": float(np.median(ms[1:] or ms))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo-id", default="local/offline-compare")
    ap.add_argument("--policy", type=Path, nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=15, help="evaluate every N frames (15 = 0.5 s)")
    args = ap.parse_args()
    prov = json.loads((args.root / "merge_provenance.json").read_text())
    val_eps = list(prov["validation_episode_indices"])
    data = pd.concat([pq.read_table(p).to_pandas() for p in sorted((args.root / "data").rglob("*.parquet"))],
                     ignore_index=True).sort_values("index").reset_index(drop=True)
    states, actions = np.stack(data["observation.state"]), np.stack(data["action"])
    bounds = {}
    for ep, g in data.groupby("episode_index"):
        bounds[int(ep)] = (int(g["index"].min()), int(g["index"].max()) + 1)
    print(f"dataset {args.root}  validation episodes {val_eps} (demos {prov.get('validation_demos')})", flush=True)
    results = {}
    for path in args.policy:
        name = short_name(path)
        print(f"... evaluating {name}", flush=True)
        results[name] = evaluate(path, args.root, args.repo_id, val_eps, args.stride, states, actions, bounds)
    cols = [("contexts", "n", "{:.0f}"), ("pos_first_cm", "pos 1st cm", "{:.2f}"),
            ("pos_chunk_cm", f"pos {H}-step cm", "{:.2f}"), ("pos_chunk_median_cm", "median cm", "{:.2f}"),
            ("angle_chunk_deg", "angle deg", "{:.1f}"), ("gripper_mae", "grip MAE", "{:.3f}"),
            ("gripper_state_acc", "grip acc", "{:.1%}"), ("hold_baseline_cm", "hold cm", "{:.2f}"),
            ("inference_ms", "infer ms", "{:.0f}")]
    width = max(len(n) for n in results) + 2
    print("\n" + "model".ljust(width) + "".join(h.rjust(14) for _, h, _ in cols))
    for name, r in results.items():
        print(name.ljust(width) + "".join(f.format(r[k]).rjust(14) for k, _, f in cols))
    print("\nLower cm/deg/MAE is better; higher grip acc is better. 'hold cm' = error of a model that never moves"
          " (a useful model must be well below it). Validation episodes were never trained on.")


if __name__ == "__main__":
    main()
