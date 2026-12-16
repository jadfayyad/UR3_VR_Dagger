"""Merge validated measured-TCP episodes with measured gripper state."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from lerobot.datasets.aggregate import aggregate_datasets


def numeric(root):
    return pd.concat([pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=project / "data/lerobot_v3")
    parser.add_argument("--root", type=Path, default=project / "data/lerobot/ur3_actual_gripper_v3")
    parser.add_argument("--max-demo", type=int, help="Highest included demo number (inclusive)")
    parser.add_argument("--exclude", type=int, nargs="*", default=[], help="Demo numbers to exclude")
    parser.add_argument("--validation-demos", type=int, nargs="*", default=[], help="Explicit holdout demo numbers; placed last for native LeRobot split")
    args = parser.parse_args()
    if len(set(args.validation_demos)) != len(args.validation_demos):
        parser.error("Duplicate validation demos")
    if set(args.validation_demos) & set(args.exclude):
        parser.error("Validation demos overlap exclusions")
    if args.root.exists():
        raise SystemExit("Output exists; choose a new --root")
    sources = []
    reference = None
    for root in sorted(args.source.iterdir(), key=lambda p: (int(p.name[4:]) if re.fullmatch(r"demo\d+", p.name) else -1, p.name)):
        if not re.fullmatch(r"demo\d+", root.name):
            continue
        number = int(root.name[4:])
        if number in args.exclude or (args.max_demo is not None and number > args.max_demo):
            print(f"Exclude {root.name}", flush=True)
            continue
        if not (root / "meta/info.json").is_file():
            print(f"Skip incomplete {root.name}", flush=True)
            continue
        prov = json.loads((root / "capture_provenance.json").read_text())
        info = json.loads((root / "meta/info.json").read_text())
        assert prov["state_schema"] == "ur3_tcp_gripper_v3", root
        assert prov["action_source"] == "actual_next" and prov["action_offset_frames"] == 1, root
        assert not prov.get("include_command_rejections") and not prov["quality"]["invalid_after_start"], root
        assert info["fps"] == 30 and info["total_episodes"] == 1, root
        features = info["features"]
        assert features["observation.state"]["shape"] == [16], root
        assert features["action"]["shape"] == [10], root
        signature = {k: (v["shape"], v.get("names")) for k, v in features.items()}
        if reference is None:
            reference = signature
        assert signature == reference, root
        df = numeric(root)
        state, action = np.stack(df["observation.state"]), np.stack(df["action"])
        assert np.isfinite(state).all() and np.isfinite(action).all(), root
        np.testing.assert_allclose(action[:-1, :9], state[1:, 6:15], atol=1e-6)
        assert (root / "gripper_feedback.jsonl").is_file(), root
        sources.append(root)
    assert sources, "No validated episodes"
    validation_names = [f"demo{n}" for n in args.validation_demos]
    missing = set(validation_names) - {p.name for p in sources}
    if missing:
        raise SystemExit(f"Validation demos unavailable: {sorted(missing)}")
    train_sources = [p for p in sources if p.name not in validation_names]
    if not train_sources:
        raise SystemExit("No training episodes")
    validation_sources = [next(p for p in sources if p.name == name) for name in validation_names]
    sources = train_sources + validation_sources
    if validation_sources:
        tasks = {task for p in sources for task in pd.read_parquet(p / "meta/tasks.parquet").index}
        if len(tasks) != 1:
            raise SystemExit("Explicit tail holdout currently requires one task")
    aggregate_datasets(repo_ids=["local/ur3-demo"] * len(sources),
                       roots=sources, aggr_repo_id="local/ur3-actual-gripper-v3",
                       aggr_root=args.root, concatenate_videos=False, concatenate_data=False)
    merged = numeric(args.root).sort_values("index")
    expected = pd.concat([numeric(p) for p in sources], ignore_index=True)
    for key in ("observation.state", "action"):
        np.testing.assert_array_equal(np.stack(merged[key]), np.stack(expected[key]))
    assert merged["episode_index"].nunique() == len(sources)
    provenance = dict(action_source="actual_next", action_offset_frames=1,
                      state_schema="ur3_tcp_gripper_v3", validated=True,
                      total_episodes=len(sources), total_frames=len(merged),
                      sources=[str(p.resolve()) for p in sources],
                      selection={"max_demo": args.max_demo, "excluded": args.exclude},
                      train_demos=[p.name for p in train_sources],
                      validation_demos=validation_names,
                      train_episode_indices=list(range(len(train_sources))),
                      validation_episode_indices=list(range(len(train_sources), len(sources))))
    with (args.root / "gripper_feedback.jsonl").open("w") as out:
        for ep, source in enumerate(sources):
            for line in (source / "gripper_feedback.jsonl").read_text().splitlines():
                row = json.loads(line)
                row.update(episode_index=ep, source_demo=source.name)
                out.write(json.dumps(row) + "\n")
    (args.root / "merge_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
