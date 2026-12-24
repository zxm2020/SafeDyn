"""Shared view positions for RGB-D rendering and policy evaluation."""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def view_index():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=int, choices=range(5), default=0,
                        help="0 for the start, 1 to 4 for fifths of the reference path")
    return parser.parse_args().view


def observations(view):
    return ROOT / "inputs" / ("obs" if view == 0 else f"obs_{view}")


def policy_output(view):
    return ROOT / "results" / ("etp.csv" if view == 0 else f"etp_{view}.csv")


def position(route, view, pathfinder):
    if view == 0:
        return route["start_position"]
    points = np.asarray(route["reference_path"], dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(lengths)]
    distance = arc[-1] * view / 5
    xyz = np.array([np.interp(distance, arc, column) for column in points.T])
    snapped = pathfinder.snap_point(xyz)
    if not np.isfinite(snapped).all():
        raise ValueError(f"Unreachable view {view} for episode {route['episode_id']}")
    return snapped
