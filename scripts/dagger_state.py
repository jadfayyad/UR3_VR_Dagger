"""DAgger session state, with no ROS, sockets or model dependencies."""
READY_RTDE = frozenset(('IDLE', 'TRACKING', 'READY_RELEASED'))


class DaggerState:
    def __init__(self, session, execute=False, checkpoint='', policy_config=None):
        self.session, self.execute, self.checkpoint = session, execute, checkpoint
        self.policy_config = dict(policy_config or {})
        self.phase, self.mode, self.epoch = 'paused', None, None
        self.intervention_id, self.reason = 0, 'connected; explicit selection required'

    def begin(self, target):
        if target not in ('STOP', 'VR', 'POLICY'):
            raise ValueError('invalid mode')
        if not self.execute:
            raise ValueError('preview connection cannot change control mode')
        if self.phase == 'fault' and target != 'STOP':
            raise ValueError('fault latched: acknowledge with STOP before selecting a source')
        self.phase, self.reason = 'switching', 'requested ' + target

    def confirm(self, mode, epoch):
        self.mode, self.epoch = mode, epoch
        self.phase = {'STOP': 'paused', 'VR': 'human', 'POLICY': 'policy'}[mode]
        if mode == 'VR':
            self.intervention_id += 1
        self.reason = 'confirmed ' + mode

    def fault(self, reason):
        self.phase, self.reason = 'fault', reason

    def observe(self, control, rtde):
        if self.phase in ('human', 'policy'):
            if (control['mode'], control['epoch']) != (self.mode, self.epoch):
                self.fault('control mode/epoch changed externally: ' + str(control.get('reason')))
            elif rtde not in READY_RTDE:
                self.fault('RTDE not ready: ' + rtde)

    def status(self, control, rtde, active=False, servo_active=False, clutch=False, pause_confirmed=False):
        human = bool(self.execute and self.phase == 'human' and self.mode == 'VR'
                     and control['mode'] == 'VR' and control['epoch'] == self.epoch)
        motion = bool(human and rtde == 'TRACKING' and active and servo_active and clutch)
        pause = bool(human and pause_confirmed and rtde in ('IDLE', 'READY_RELEASED')
                     and not active and not servo_active and not clutch)
        return {'schema': 2, 'control_source': control['mode'],
                'expert_motion': motion, 'expert_pause': pause, 'session': self.session, 'phase': self.phase,
                'mode': control['mode'], 'epoch': control['epoch'],
                'expected_epoch': self.epoch, 'intervention_id': self.intervention_id,
                'expert': motion or pause,
                'reason': self.reason, 'checkpoint': self.checkpoint, 'policy_config': self.policy_config,
                'execute': self.execute}
