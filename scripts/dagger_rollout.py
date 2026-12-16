"""Keyboard DAgger runner. Loads weights once; never changes ordinary rollout defaults."""
import argparse
import math
import os
from pathlib import Path
import queue
import select
import sys
import threading
import time


class Keyboard:
    def __init__(self):
        self.events = queue.Queue()
        self.done = threading.Event()
        self.settings = None

    def __enter__(self):
        if sys.stdin.isatty():
            import termios
            import tty
            self.settings = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        threading.Thread(target=self.read, daemon=True).start()
        return self

    def read(self):
        while not self.done.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], .1)
            if ready:
                value = os.read(sys.stdin.fileno(), 1).decode('utf-8', errors='ignore')
                if not value:
                    self.events.put('q')
                    return
                if value.lower() in 'pv sq'.replace(' ', ''):
                    self.events.put(value.lower())

    def drain(self):
        result = []
        while True:
            try:
                result.append(self.events.get_nowait())
            except queue.Empty:
                return result

    def __exit__(self, *_):
        self.done.set()
        if self.settings is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.settings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--socket', default='data/ipc/ur3_dagger.sock')
    p.add_argument('--execute', action='store_true', help='Enable explicit keyboard VR/POLICY selection')
    p.add_argument('--scheduler', choices=['DDIM', 'DDPM'], default='DDIM')
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--duration', type=float, default=0, help='0 means until q')
    p.add_argument('--gripper-mode', choices=['continuous', 'hysteresis'], default='continuous')
    p.add_argument('--gripper-open-threshold', type=float)
    p.add_argument('--gripper-close-threshold', type=float)
    args = p.parse_args()
    if (args.steps < 1 or not math.isfinite(args.fps) or args.fps <= 0
            or not math.isfinite(args.duration) or args.duration < 0):
        p.error('invalid inference steps/fps/duration')
    # Imports and weights are loaded before any connection or mode request.
    import numpy as np
    import torch
    from diffusers import DDIMScheduler, DDPMScheduler
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot_robot_ur3.robot import UR3ROS, UR3ROSConfig
    from lerobot_robot_ur3.protocol import ACTION_NAMES

    class DaggerRobot(UR3ROS):
        def _rpc(self, request):
            if request.get('op') == 'hello':
                request = {**request, 'checkpoint': str(args.policy.resolve()), 'policy_config': {
                    'scheduler': args.scheduler, 'inference_steps': args.steps,
                    'fps': args.fps, 'gripper_mode': self.config.gripper_mode,
                    'gripper_open_threshold': self.config.gripper_open_threshold,
                    'gripper_close_threshold': self.config.gripper_close_threshold}}
            result = super()._rpc(request)
            if request.get('op') == 'hello' and not result[0].get('dagger'):
                raise RuntimeError('not a DAgger endpoint; use data/ipc/ur3_dagger.sock')
            return result

        def status(self):
            return self._rpc({'op': 'status'})[0]['dagger']

        def transition(self, mode, epoch):
            return self._rpc({'op': 'transition', 'mode': mode, 'expected_epoch': epoch})[0]['dagger']

    cfg = DiffusionConfig.from_pretrained(args.policy)
    if cfg.input_features['observation.state'].shape not in [(16,), [16], (15,), [15]]:
        raise ValueError('unsupported state shape')
    torch.set_num_threads(4)
    policy = DiffusionPolicy.from_pretrained(args.policy, config=cfg).cuda().eval()
    scheduler = DDIMScheduler if args.scheduler == 'DDIM' else DDPMScheduler
    if args.steps > cfg.num_train_timesteps:
        p.error('inference steps exceed trained diffusion timesteps')
    policy.diffusion.noise_scheduler = scheduler.from_config(policy.diffusion.noise_scheduler.config)
    policy.diffusion.num_inference_steps = args.steps
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=args.policy,
        preprocessor_overrides={'device_processor': {'device': 'cuda'}})
    robot_cfg = UR3ROSConfig(socket_path=args.socket, dry_run=not args.execute,
        include_gripper_state=cfg.input_features['observation.state'].shape[0] == 16,
        warmup_actions=0, gripper_mode=args.gripper_mode)
    if args.gripper_open_threshold is not None:
        robot_cfg.gripper_open_threshold = args.gripper_open_threshold
    if args.gripper_close_threshold is not None:
        robot_cfg.gripper_close_threshold = args.gripper_close_threshold
    robot = DaggerRobot(robot_cfg)

    def reset():
        policy.reset()
        pre.reset()
        post.reset()
        robot._reset_gripper()

    def predict(observation):
        batch = {'observation.state': torch.tensor(
            [observation[k+'.pos'] for k in robot.state_names], dtype=torch.float32).unsqueeze(0)}
        for camera in ('wrist', 'external'):
            batch['observation.images.'+camera] = torch.from_numpy(np.ascontiguousarray(
                observation[camera])).permute(2, 0, 1).float().unsqueeze(0)/255.
        with torch.inference_mode():
            action = post(policy.select_action(pre(batch))).squeeze(0).cpu().numpy()
        return {name+'.pos': float(v) for name, v in zip(ACTION_NAMES, action)}

    print('Keys: p = POLICY, v = VR takeover, s = STOP/acknowledge fault, q = quit.', flush=True)
    print('Execute enabled.' if args.execute else 'PREVIEW ONLY: keys never change control mode.', flush=True)
    status = None
    preview = False
    running = True
    local_fault = False
    last_summary = None
    start = time.monotonic()
    try:
        robot.connect()
        # Warm the CUDA path only on observations, without sending an action.
        for _ in range(2):
            predict(robot.get_observation())
        reset()
        with Keyboard() as keyboard:
            def commands():
                nonlocal status, preview, running, local_fault
                changed = False
                keys = keyboard.drain()
                # STOP/quit takes priority over a queued resume.
                if 'q' in keys:
                    keys = ['q']
                elif 's' in keys:
                    keys = ['s']
                elif 'v' in keys:
                    keys = ['v']
                for key in keys:
                    changed = True
                    reset()
                    if key == 'q':
                        running = False
                        return True
                    if local_fault and key not in ('s', 'q'):
                        print('Fault latched: press s before selecting p/v.', flush=True)
                        continue
                    if key == 's':
                        local_fault = False
                    if not args.execute:
                        preview = key == 'p'
                        print('Preview running' if preview else 'Preview paused', flush=True)
                        continue
                    status = robot.status()
                    target = {'p': 'POLICY', 'v': 'VR', 's': 'STOP'}[key]
                    status = robot.transition(target, status['epoch'])
                    if target == 'VR':
                        print('VR selected: release and press right Trigger to re-anchor; p explicitly resumes.', flush=True)
                return changed

            while running and (not args.duration or time.monotonic()-start < args.duration):
                tick = time.monotonic()
                try:
                    if commands() or not running:
                        continue
                    status = robot.status()
                    summary = (status['phase'], status['mode'], status['epoch'], status['reason'])
                    if summary != last_summary:
                        print('DAgger:', summary, flush=True)
                        last_summary = summary
                        if status['phase'] != 'policy':
                            reset()
                    autonomous = status['phase'] == 'policy' if args.execute else preview
                    if autonomous:
                        observation = robot.get_observation()
                        action = predict(observation)
                        # A key pressed while diffusion was calculating discards its output.
                        if commands() or not running:
                            continue
                        current = robot.status()
                        if args.execute and (current['phase'] != 'policy' or current['epoch'] != status['epoch']):
                            reset()
                            continue
                        robot.send_action(action)
                except (RuntimeError, ValueError) as exc:
                    reset()
                    preview = False
                    local_fault = True
                    if args.execute:
                        try:
                            robot._rpc({'op': 'fault', 'reason': str(exc)})
                        except (RuntimeError, ValueError, OSError):
                            pass
                    print('DAgger paused/fault:', exc, '; use s, then explicitly select p/v.', flush=True)
                time.sleep(max(0., 1/args.fps-(time.monotonic()-tick)))
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()  # Dedicated coordinator conditionally stops only our owned epoch.


if __name__ == '__main__':
    main()
