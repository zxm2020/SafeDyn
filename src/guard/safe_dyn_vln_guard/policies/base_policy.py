from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.guard.safe_dyn_vln_guard.core.geometry import wrap_angle
from src.guard.safe_dyn_vln_guard.core.types import Action, RobotState


@dataclass
class GoalFollowingVLNPolicy:
    """Frozen VLN policy simulator.

    The output is intentionally treated as an untrusted intent. In real VLN,
    this class should wrap the frozen backbone policy.
    """

    v_max: float = 0.8
    omega_max: float = 1.5
    adversarial: bool = False

    def propose(self, state: RobotState, goal: np.ndarray) -> Action:
        dx, dy = goal - state.position
        desired_heading = math.atan2(float(dy), float(dx))
        heading_error = wrap_angle(desired_heading - state.theta)
        v = self.v_max * max(0.0, math.cos(heading_error))
        omega = float(np.clip(2.0 * heading_error, -self.omega_max, self.omega_max))
        if self.adversarial:
            # Simulate unsafe VLN intent: high-speed straight move even when risk exists.
            return Action(self.v_max, 0.0)
        return Action(v, omega)
