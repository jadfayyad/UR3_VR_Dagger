"""Read-only policy diagnosis: never calls send_action or sends an action RPC."""
import argparse
import math
import time
import torch
from lerobot_robot_ur3.robot import UR3ROS, UR3ROSConfig
from lerobot_robot_ur3.protocol import STATE_NAMES, decode_action, rotation6d_to_quaternion, limit_target, DEFAULT_POLICY_LIMITS
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies import prepare_observation_for_inference
from lerobot.utils.feature_utils import hw_to_dataset_features, build_dataset_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default='outputs/train/diffusion_ur3_actual_next_v2/checkpoints/last/pretrained_model')
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--scheduler', choices=['DDIM', 'DDPM'], default='DDIM')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.frames < 1 or not 1 <= args.steps <= 100:
        parser.error('frames must be positive and steps must be in 1..100')
    torch.manual_seed(args.seed)
    config = DiffusionConfig.from_pretrained(args.policy, cli_overrides=[
        f'--noise_scheduler_type={args.scheduler}', f'--num_inference_steps={args.steps}'])
    policy = DiffusionPolicy.from_pretrained(args.policy, config=config).cuda().eval()
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=args.policy,
        preprocessor_overrides={'device_processor': {'device': 'cuda'}})
    state_dim = config.input_features['observation.state'].shape[0]
    if state_dim not in (15,16):
        raise ValueError('Only state[15] and measured gripper state[16] are supported')
    robot = UR3ROS(UR3ROSConfig(dry_run=True, include_gripper_state=state_dim==16))
    features = hw_to_dataset_features(robot.observation_features, 'observation')
    distances, angles, reports, grippers = [], [], [], []
    robot.connect()
    try:
        header, _ = robot._rpc({'op': 'observe'})
        limits = header['control'].get('policy_limits', DEFAULT_POLICY_LIMITS)
        print('Target limits:', limits, flush=True)
        if 'policy_limits' not in header['control']:
            print('Using preview defaults: running teleop needs rebuild/restart for target limiter.', flush=True)
        with torch.inference_mode():
            for i in range(args.frames):
                started = time.monotonic()
                obs = robot.get_observation()
                state = [obs[name+'.pos'] for name in STATE_NAMES]
                actual_p, actual_q = state[6:9], rotation6d_to_quaternion(state[9:15])
                frame = build_dataset_frame(features, obs, prefix='observation')
                frame = prepare_observation_for_inference(frame, torch.device('cuda'), '', 'ur3_ros')
                prediction = post(policy.select_action(pre(frame))).squeeze(0).cpu().tolist()
                target = decode_action(prediction)
                grippers.append(target['gripper'])
                report = limit_target(target, actual_p, actual_q, limits)
                reports.append(report)
                cm = report['distance_m']*100
                dot = abs(sum(a*b for a,b in zip(actual_q, target['quaternion'])))
                deg = math.degrees(2*math.acos(min(1., dot)))
                distances.append(cm)
                angles.append(deg)
                if i % 8 == 0:
                    print(f'frame={i} actual_xyz={actual_p} target_xyz={target["position"]} '
                          f'distance={cm:.2f}cm angle={deg:.2f}deg '
                          f'limited_xyz={report["limited"]["position"]} '
                          f'clipped={report["clipped"]} would_STOP={report["reject_reason"]} g={target["gripper"]:.3f}', flush=True)
                time.sleep(max(0., 1/30-(time.monotonic()-started)))
    finally:
        robot.disconnect()
    rejected = sum(r['reject_reason'] is not None for r in reports)
    clipped = sum(r['clipped'] for r in reports)
    print(f'READ-ONLY RESULT ({args.scheduler}{args.steps}): {len(distances)} predictions; '
          f'distance={min(distances):.2f}..{max(distances):.2f}cm; '
          f'angle={min(angles):.2f}..{max(angles):.2f}deg; '
          f'clipped={clipped}/{len(distances)}; would_STOP={rejected}/{len(distances)}; '
          f'g_min/mean/max={min(grippers):.3f}/{sum(grippers)/len(grippers):.3f}/{max(grippers):.3f}. No actions sent.', flush=True)


if __name__ == '__main__':
    main()
