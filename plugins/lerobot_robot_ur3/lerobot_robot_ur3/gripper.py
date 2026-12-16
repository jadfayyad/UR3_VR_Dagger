"""Optional POLICY command hysteresis, independent of measured finger closure."""
import math


class GripperHysteresis:
    def __init__(self, open_threshold=.2, close_threshold=.7):
        if not (math.isfinite(open_threshold) and math.isfinite(close_threshold)
                and 0 <= open_threshold < close_threshold <= 1):
            raise ValueError('gripper thresholds must satisfy 0 <= open < close <= 1')
        self.open_threshold, self.close_threshold = open_threshold, close_threshold
        self.state = None

    def reset(self, requested=None):
        if requested is not None and (not math.isfinite(requested) or not 0 <= requested <= 1):
            raise ValueError('initial gripper command must be finite and within [0,1]')
        # Preserve the last requested command, not measured POS: contact can stop
        # the fingers before they reach a close target. Do not guess open on startup.
        self.state = requested

    def target(self, predicted):
        if not math.isfinite(predicted) or not 0 <= predicted <= 1:
            raise ValueError('predicted gripper must be finite and within [0,1]')
        if self.state is None:
            raise ValueError('gripper hysteresis needs a known initial requested command')
        if predicted <= self.open_threshold:
            return 0.
        if predicted >= self.close_threshold:
            return 1.
        return self.state
