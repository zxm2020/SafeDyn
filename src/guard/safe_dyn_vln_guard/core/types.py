from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


Array = np.ndarray


class RuntimeMode(str, Enum):
    NOMINAL = "nominal"
    CAUTIOUS = "cautious"
    YIELD = "yield"
    EMERGENCY_STOP = "emergency_stop"


class PlannerMode(str, Enum):
    NOMINAL = "nominal"
    PASS_LEFT = "pass_left"
    PASS_RIGHT = "pass_right"
    YIELD = "yield"
    CAUTIOUS = "cautious"


@dataclass(frozen=True)
class RobotState:
    """Planar unicycle robot state."""

    x: float
    y: float
    theta: float
    v: float = 0.0
    omega: float = 0.0
    radius: float = 0.25

    @property
    def position(self) -> Array:
        return np.array([self.x, self.y], dtype=float)


@dataclass(frozen=True)
class Action:
    """Control action. For VLN output this is only an untrusted intent."""

    v: float
    omega: float

    def clipped(self, v_max: float, omega_max: float) -> "Action":
        return Action(
            float(np.clip(self.v, -v_max, v_max)),
            float(np.clip(self.omega, -omega_max, omega_max)),
        )

    @staticmethod
    def stop() -> "Action":
        return Action(0.0, 0.0)


@dataclass
class EntityState:
    """Tracked dynamic entity state."""

    entity_id: str
    position: Array
    velocity: Array
    radius: float
    covariance: Array
    confidence: float
    last_seen_time: float
    missed_frames: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Tube:
    """Predicted occupied tube for one entity over a finite horizon."""

    entity_id: str
    centers: Array  # shape: [H, 2]
    radii: Array  # shape: [H]
    kind: str  # "plan" or "cert"

    def horizon(self) -> int:
        return int(self.centers.shape[0])


@dataclass
class TubeBatch:
    tubes: List[Tube]
    dt: float
    horizon: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    actions: List[Action]
    states: List[RobotState]
    mode: PlannerMode
    cost: float
    created_at: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def first_action_or_stop(self) -> Action:
        return self.actions[0] if self.actions else Action.stop()


@dataclass
class SafetyFilterResult:
    nominal_action: Action
    filtered_action: Action
    feasible: bool
    urgent_slack: float
    intervention_norm: float
    active_constraints: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CertifiedResult:
    action: Action
    certified: bool
    runtime_mode: RuntimeMode
    reason: str
    filter_result: Optional[SafetyFilterResult] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VisibilityBoundary:
    """Unknown boundary representation for visibility-aware speed certification."""

    min_visible_distance: float
    boundary_points: Optional[Array] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricsRecord:
    scenario: str
    method: str
    seed: int
    collision: bool
    near_miss: bool
    success: bool
    timeout: bool
    deadlock: bool
    false_safe_count: int
    certified_action_count: int
    qp_intervention_count: int
    certified_yield_count: int
    planner_runtime_ms: List[float] = field(default_factory=list)
    shield_runtime_ms: List[float] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
