from __future__ import annotations

import numpy as np


def rotation_matrix(axis: tuple[float, float, float] | np.ndarray, angle: float) -> np.ndarray:
    vector = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("Rotation axis cannot be zero.")
    x, y, z = vector / norm
    c, s = np.cos(angle), np.sin(angle)
    one_minus_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=float,
    )


def homogeneous_transform(
    rotation: np.ndarray | None = None,
    translation: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    if rotation is not None:
        matrix = np.asarray(rotation, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError("Rotation matrix must have shape (3, 3).")
        transform[:3, :3] = matrix
    vector = np.asarray(translation, dtype=float)
    if vector.shape != (3,):
        raise ValueError("Translation must contain exactly three values.")
    transform[:3, 3] = vector
    return transform


def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Standard Denavit-Hartenberg homogeneous transformation matrix."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def forward_kinematics_dh(parameters: list[tuple[float, float, float, float]]) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    for a, alpha, d, theta in parameters:
        transform = transform @ dh_transform(a, alpha, d, theta)
    return transform
