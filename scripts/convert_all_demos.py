"""Convert data/bags/demoN into separate, equally named LeRobot datasets."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bags-dir', type=Path, default=project / 'data/bags_clean_table')
    parser.add_argument('--output-dir', type=Path, default=project / 'data/lerobot_clean_table')
    parser.add_argument('--repo-id', default='local/ur3-demo')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--fps', type=int)
    parser.add_argument('--max-age', type=float)
    parser.add_argument('--task', help='Override task for every episode; otherwise use each episode.json')
    parser.add_argument('--images', action='store_true')
    parser.add_argument('--include-gripper-state', action='store_true')
    parser.add_argument('--include-command-rejections', action='store_true')
    parser.add_argument('--action-source', choices=['actual_next','vr_target'], default='actual_next')
    parser.add_argument('--action-offset-frames', type=int, default=1)
    args = parser.parse_args()
    if args.include_command_rejections and args.action_source!='actual_next':
        parser.error('include-command-rejections requires actual_next')
    if args.action_offset_frames<1:
        parser.error('action-offset-frames must be positive')
    if not args.bags_dir.is_dir():
        parser.error(f'Bag directory does not exist: {args.bags_dir}')
    demos = sorted((p for p in args.bags_dir.iterdir() if p.is_dir() and re.fullmatch(r'demo\d+', p.name)),
                   key=lambda p: (int(p.name[4:]), p.name))
    if not demos:
        parser.error('No demoN directories found')
    results = []
    logs = args.output_dir / '_conversion_logs'
    if not args.dry_run:
        logs.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(demos, 1):
        output = args.output_dir / source.name
        row = {'demo': source.name, 'source': str(source), 'output': str(output)}
        if (output / 'capture_provenance.json').is_file() and (output / 'meta/info.json').is_file():
            provenance = json.loads((output/'capture_provenance.json').read_text())
            existing_source = provenance.get('action_source', 'vr_target')
            existing_offset = provenance.get('action_offset_frames', 0)
            expected_offset = args.action_offset_frames if args.action_source == 'actual_next' else 0
            if (existing_source != args.action_source or existing_offset != expected_offset
                    or (provenance.get('state_schema')=='ur3_tcp_gripper_v3') != args.include_gripper_state
                    or provenance.get('include_command_rejections',False) != args.include_command_rejections):
                row.update(status='failed', error='Existing dataset uses different action labels; choose a new --output-dir')
                print(f'[{index}/{len(demos)}] FAIL {source.name}: {row["error"]}', flush=True)
                results.append(row)
                continue
            row['status'] = 'skipped'
            print(f'[{index}/{len(demos)}] SKIP {source.name}: already converted', flush=True)
        elif output.exists():
            row.update(status='failed', error='Output exists but is incomplete; move it aside before retrying')
            print(f'[{index}/{len(demos)}] FAIL {source.name}: {row["error"]}', flush=True)
        else:
            command = [sys.executable, str(Path(__file__).with_name('bag_dataset.py')), 'convert', str(source),
                       '--root', str(output), '--repo-id', args.repo_id,
                       '--action-source', args.action_source, '--action-offset-frames', str(args.action_offset_frames)]
            for option, value in (('--fps', args.fps), ('--max-age', args.max_age), ('--task', args.task)):
                if value is not None:
                    command += [option, str(value)]
            if args.include_command_rejections:
                command.append('--include-command-rejections')
            if args.include_gripper_state:
                command.append('--include-gripper-state')
            if args.images:
                command.append('--images')
            print(f'[{index}/{len(demos)}] CONVERT {source.name} -> {output}', flush=True)
            if args.dry_run:
                row['status'] = 'planned'
            else:
                log_path = logs / f'{source.name}.log'
                with log_path.open('w') as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
                row.update(status='converted' if code == 0 else 'failed', exit_code=code, log=str(log_path))
                print(f'  {row["status"].upper()}; log: {log_path}', flush=True)
                if code:
                    print(log_path.read_text(errors='replace')[-1500:], flush=True)
        results.append(row)
    counts = dict(Counter(row['status'] for row in results))
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    if not args.dry_run:
        report = args.output_dir / '_batch_report.json'
        report.write_text(json.dumps({'counts': counts, 'results': results}, ensure_ascii=False, indent=2) + '\n')
        print(f'Report: {report}')
    return 1 if counts.get('failed') else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\nInterrupted; existing outputs were preserved.', file=sys.stderr)
        raise SystemExit(130)
