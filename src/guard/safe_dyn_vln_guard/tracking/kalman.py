from __future__ import annotations

import numpy as np


class ConstantVelocityKalman:
    """Small constant-velocity Kalman filter for 2D entity tracking."""

    def __init__(self, process_noise: float = 0.05, measurement_noise: float = 0.05):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def predict(self, mean: np.ndarray, cov: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        f = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
        )
        q = self.process_noise * np.eye(4)
        return f @ mean, f @ cov @ f.T + q

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        r = self.measurement_noise * np.eye(2)
        innovation = z - h @ mean
        s = h @ cov @ h.T + r
        k = cov @ h.T @ np.linalg.inv(s)
        new_mean = mean + k @ innovation
        new_cov = (np.eye(4) - k @ h) @ cov
        return new_mean, new_cov
