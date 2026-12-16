"""Unified, source-aware conversion. POLICY/unknown sources are never expert labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
import bag_dataset as base
import export_dagger as corrections


def source_contract(path):
    metadata_path = path / 'episode.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    modes = set(); has_dagger = False; has_policy = False
    with AnyReader([base.bag_path(path)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        topics = {corrections.CONTROL, '/teleop/control_mode', corrections.DAGGER, '/policy/command'}
        connections = [c for c in reader.connections if c.topic in topics]
        # rosbags treats an empty connection filter as ALL topics.
        records = reader.messages(connections=connections) if connections else ()
        for connection, _, raw in records:
            msg = reader.deserialize(raw, connection.msgtype)
            if connection.topic == corrections.DAGGER:
                has_dagger = True
            elif connection.topic == '/policy/command':
                has_policy = True
            elif connection.topic == corrections.CONTROL:
                try:
                    modes.add(json.loads(msg.data)['mode'])
                except (ValueError, KeyError, TypeError):
                    modes.add('UNKNOWN')
            else:
                modes.add(msg.data)
    clean = bool(metadata.get('finished_unix_ns') and metadata.get('recorder_exit_code') == 0
                 and not metadata.get('forced_shutdown'))
    return dict(collection_mode=metadata.get('collection_mode'), cleanly_finalized=clean, modes=sorted(modes),
                has_dagger=has_dagger, has_policy=has_policy)


def resolve_selection(contract, requested):
    mixed = contract['collection_mode'] == 'dagger' or contract['has_dagger']
    if requested == 'auto':
        if mixed:
            return 'corrections'
        if contract['collection_mode'] == 'demonstration' or 'VR' in contract['modes']:
            requested = 'demonstration'
        else:
            raise ValueError('Unknown recording source. For independently verified legacy human bags, '
                             'explicitly select --selection demonstration; missing tags never mean POLICY or expert.')
    if requested == 'corrections':
        if contract['collection_mode'] != 'dagger' or not contract['has_dagger']:
            raise ValueError('Corrections require a marked DAgger recording and /dagger/status provenance')
        return requested
    if mixed or contract['has_policy'] or any(m not in ('VR', 'STOP') for m in contract['modes']):
        raise ValueError('Demonstration cannot include POLICY, UNKNOWN or mixed DAgger sources; '
                         'use --selection corrections with valid provenance')
    return requested


def run_one(args):
    contract = source_contract(args.path)
    selection = resolve_selection(contract, args.selection)
    print(json.dumps(dict(selection=selection, source_contract=contract)), flush=True)
    if (not args.inspect and contract['collection_mode'] == 'demonstration'
            and not contract['cleanly_finalized']):
        raise ValueError('New demonstration must be cleanly finalized before conversion')
    if selection == 'corrections':
        return corrections.export(argparse.Namespace(**{**vars(args), 'fps': 30}))
    common = dict(path=args.path, fps=30, max_age=args.max_age, min_frames=args.min_frames,
                  initial_gripper=None, action_source='actual_next', include_gripper_state=True,
                  include_command_rejections=False, action_offset_frames=1, task=None,
                  images=args.images, repo_id='local/ur3-demo', root=args.root)
    legacy = argparse.Namespace(**common)
    if args.inspect:
        return base.inspect_bag(legacy)
    base.convert(legacy)
    return {'selection': selection, 'root': str(args.root)}


def signature(args, source):
    metadata = source / 'episode.json'
    return dict(selector_version=2, selection=args.selection, pause_policy=args.pause_policy,
                max_age=args.max_age, min_frames=args.min_frames, images=args.images,
                source=str(source.resolve()), episode_metadata=json.loads(metadata.read_text()) if metadata.exists() else None)


def convert(args):
    if args.inspect:
        return run_one(args)
    if args.root is None:
        raise ValueError('--root is required for conversion')
    if args.root.exists():
        raise ValueError('output exists; choose a new --root (no automatic overwrite)')
    result = run_one(args)
    (args.root / 'conversion_selection.json').write_text(json.dumps(signature(args, args.path), indent=2)+'\n')
    return result


def batch(args):
    paths = sorted((p for p in args.path.iterdir() if p.is_dir() and re.fullmatch(r'demo\d+', p.name)),
                   key=lambda p: int(p.name[4:]))
    if not paths:
        raise ValueError('No demoN directories found')
    args.root.mkdir(parents=True, exist_ok=True)
    logs = args.root / '_conversion_logs'; logs.mkdir(exist_ok=True)
    results = []
    for source in paths:
        output = args.root / source.name
        row = dict(source=str(source), output=str(output))
        try:
            if output.exists():
                marker = output / 'conversion_selection.json'
                if not marker.exists() or json.loads(marker.read_text()) != signature(args, source):
                    raise ValueError('Existing output incomplete or different selection/version; choose a new root')
                manifest = output / 'dagger_export.json'
                if manifest.exists():
                    exported = json.loads(manifest.read_text())
                    if (not exported.get('complete') or not exported.get('outputs')
                            or any(not (Path(item['root'])/'meta/info.json').exists() for item in exported['outputs'])):
                        raise ValueError('Incomplete correction export')
                elif not (output/'meta/info.json').exists():
                    raise ValueError('Incomplete demonstration dataset')
                row['status'] = 'skipped'
            else:
                command = [sys.executable, str(Path(__file__).resolve()), 'convert', str(source),
                           '--root', str(output), '--selection', args.selection, '--pause-policy', args.pause_policy,
                           '--max-age', str(args.max_age), '--min-frames', str(args.min_frames)]
                if args.images: command.append('--images')
                log = logs / (source.name + '.log')
                with log.open('w') as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                row.update(status='converted' if result.returncode == 0 else 'failed', log=str(log))
        except (ValueError, OSError) as error:
            row.update(status='failed', error=str(error))
        results.append(row)
        print(json.dumps(row), flush=True)
    counts = dict(Counter(row['status'] for row in results))
    (args.root / '_batch_report.json').write_text(json.dumps(dict(counts=counts, results=results), indent=2)+'\n')
    print(json.dumps(counts))
    return int(counts.get('failed', 0) > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['inspect', 'convert', 'batch']:
        p = commands.add_parser(name)
        p.add_argument('path', type=Path)
        p.add_argument('--root', type=Path, required=name in ('convert', 'batch'))
        p.add_argument('--selection', choices=['auto','demonstration','corrections'], default='auto')
        p.add_argument('--pause-policy', choices=['include','exclude'], default='include',
                       help='Corrections: retain confirmed released VR pauses, or legacy motion-only selection')
        p.add_argument('--max-age', type=float, default=.15)
        p.add_argument('--min-frames', type=int, default=16)
        p.add_argument('--images', action='store_true')
    args = parser.parse_args(); args.inspect = args.command == 'inspect'
    if not 0 < args.max_age <= .15 or args.min_frames < 2:
        parser.error('0 < max-age <= 0.15 and min-frames >= 2 required')
    try:
        if args.command == 'batch': return batch(args)
        result = convert(args)
        return result if args.inspect and isinstance(result, int) else 0
    except (OSError, ValueError) as error:
        parser.exit(1, str(error)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
