from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np

from src.guard.safe_dyn_vln_guard.core.types import Action, RobotState, TubeBatch


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def rollout_unicycle(state: RobotState, action: Action, dt: float) -> RobotState:
    theta_next = wrap_angle(state.theta + action.omega * dt)
    x_next = state.x + action.v * math.cos(state.theta) * dt
    y_next = state.y + action.v * math.sin(state.theta) * dt
    return RobotState(
        x=x_next,
        y=y_next,
        theta=theta_next,
        v=action.v,
        omega=action.omega,
        radius=state.radius,
    )


def rollout_actions(state: RobotState, actions: Iterable[Action], dt: float) -> List[RobotState]:
    states = [state]
    cur = state
    for action in actions:
        cur = rollout_unicycle(cur, action, dt)
        states.append(cur)
    return states


def min_clearance_to_tubes(state: RobotState, tubes: TubeBatch, step: int = 0) -> float:
    if not tubes.tubes:
        return float("inf")
    clearance = float("inf")
    for tube in tubes.tubes:
        idx = min(step, tube.horizon() - 1)
        d = euclidean(state.position, tube.centers[idx]) - state.radius - float(tube.radii[idx])
        clearance = min(clearance, d)
    return clearance


def action_distance(a: Action, b: Action) -> float:
    return float(np.linalg.norm(np.array([a.v - b.v, a.omega - b.omega], dtype=float)))
