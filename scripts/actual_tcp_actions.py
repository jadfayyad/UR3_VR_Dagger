"""Measured future TCP labels. Gripper remains the command issued at observation time."""
from collections import deque
import numpy as np

ACTION_SOURCE = 'actual_next'


def check_offset(offset):
    if type(offset) is not int or offset < 1:
        raise ValueError('action-offset-frames must be a positive integer')


def relabel_action_array(states, actions, offset=1):
    """Call separately for each episode; last measured pose is held at the tail."""
    check_offset(offset)
    states, actions = np.asarray(states), np.asarray(actions)
    if states.ndim != 2 or states.shape[1] not in (15,16) or actions.shape != (len(states), 10) or not len(states):
        raise ValueError('expected one nonempty episode with state[N,15 or 16] and action[N,10]')
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError('nonfinite episode values')
    future = np.minimum(np.arange(len(states))+offset, len(states)-1)
    return np.concatenate((states[future, 6:15], actions[:, 9:10]), axis=1).astype(np.float32)


def actual_action_rows(rows, offset=1):
    """Bounded lookahead; preserve observations/timestamps and never bridge missing data."""
    check_offset(offset)
    pending = deque()

    def label(current, window):
        stamp, frame, reason = current
        if frame is None:
            return current
        if any(row[1] is None for row in window):
            raise ValueError('cannot label future actual TCP across a missing frame')
        future = window[-1][1]
        labeled = dict(frame)
        labeled['action'] = np.concatenate((future['observation.state'][6:15], frame['action'][9:10])).astype(np.float32)
        return stamp, labeled, reason

    for row in rows:
        pending.append(row)
        if len(pending) > offset:
            current = pending.popleft()
            yield label(current, list(pending))
    while pending:
        current = pending.popleft()
        yield label(current, list(pending) or [current])
