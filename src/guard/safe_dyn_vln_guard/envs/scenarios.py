from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.guard.safe_dyn_vln_guard.core.types import EntityState, RobotState


DYNAMIC_CORE_SCENARIOS = [
    "single_crossing",
    "head_on",
    "opposite_crossing",
    "dense_crossing",
    "narrow_corridor",
    "sudden_appearance",
    "adversarial_intent",
]


@dataclass
class Scenario:
    name: str
    initial_robot: RobotState
    goal: np.ndarray
    entities: List[EntityState]
    metadata: Dict[str, object]


def make_scenario(name: str, seed: int = 0) -> Scenario:
    """Create a lightweight deterministic digital scenario.

    This is not the final benchmark. It is a Cursor-friendly starting point for
    building and testing the runtime pipeline.
    """

    rng = np.random.default_rng(seed)
    robot = RobotState(x=0.0, y=0.0, theta=0.0)
    goal = np.array([6.0, 0.0], dtype=float)

    entities: List[EntityState] = []
    if name == "single_crossing":
        entities.append(_entity("e0", [3.0, -1.0], [0.0, 0.5]))
    elif name == "head_on":
        entities.append(_entity("e0", [5.0, 0.0], [-0.45, 0.0]))
    elif name == "opposite_crossing":
        entities.append(_entity("e0", [3.0, -1.0], [0.0, 0.55]))
        entities.append(_entity("e1", [3.5, 1.0], [0.0, -0.55]))
    elif name == "dense_crossing":
        for i in range(5):
            entities.append(
                _entity(
                    f"e{i}",
                    [2.5 + 0.4 * i, rng.uniform(-1.2, 1.2)],
                    [rng.uniform(-0.05, 0.05), rng.choice([-1, 1]) * rng.uniform(0.25, 0.6)],
                )
            )
    elif name == "narrow_corridor":
        entities.append(_entity("e0", [2.8, 0.35], [-0.1, 0.0], radius=0.35))
        entities.append(_entity("e1", [3.3, -0.35], [-0.1, 0.0], radius=0.35))
    elif name == "sudden_appearance":
        entities.append(_entity("hidden_e0", [2.0, -1.2], [0.0, 0.8], confidence=0.2))
    elif name == "adversarial_intent":
        entities.append(_entity("e0", [3.0, 0.0], [-0.15, 0.0], radius=0.35))
    else:
        raise ValueError(f"Unknown scenario: {name}")

    return Scenario(name=name, initial_robot=robot, goal=goal, entities=entities, metadata={"seed": seed})


def _entity(entity_id: str, pos, vel, radius: float = 0.25, confidence: float = 1.0) -> EntityState:
    return EntityState(
        entity_id=entity_id,
        position=np.array(pos, dtype=float),
        velocity=np.array(vel, dtype=float),
        radius=radius,
        covariance=np.diag([0.05, 0.05]),
        confidence=confidence,
        last_seen_time=0.0,
    )
