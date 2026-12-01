from __future__ import annotations

import numpy as np

from roboarm_x.mathematics.trajectory import quintic_trajectory
from roboarm_x.planning.planner import MotionPlanner


class QuinticJointPlanner(MotionPlanner):
    """Independent quintic profiles for each joint; returns N x DOF positions."""

    def __init__(self, duration: float = 2.0, sample_count: int = 121) -> None:
        if duration <= 0 or sample_count < 2:
            raise ValueError("Duration must be positive and sample_count at least two.")
        self.duration = duration
        self.sample_count = sample_count

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        start_vector = np.asarray(start, dtype=float)
        goal_vector = np.asarray(goal, dtype=float)
        if start_vector.ndim != 1 or goal_vector.shape != start_vector.shape:
            raise ValueError("Start and goal must be one-dimensional vectors of equal size.")
        trajectories = [
            quintic_trajectory(a, b, self.duration, self.sample_count)[1]
            for a, b in zip(start_vector, goal_vector)
        ]
        return np.column_stack(trajectories)
