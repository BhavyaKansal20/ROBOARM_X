from __future__ import annotations

from collections.abc import Callable

import numpy as np

from roboarm_x.planning.planner import MotionPlanner

CollisionPredicate = Callable[[np.ndarray], bool]


class RRTPlanner(MotionPlanner):
    """Sampling-based joint-space RRT with edge validation and shortcut smoothing."""

    def __init__(
        self,
        bounds: tuple[tuple[float, float], ...] | list[tuple[float, float]],
        collision_free: CollisionPredicate | None = None,
        step_size: float = 0.18,
        edge_resolution: float = 0.035,
        max_iterations: int = 5000,
        goal_bias: float = 0.12,
        seed: int | None = 7,
    ) -> None:
        self.bounds = np.asarray(bounds, dtype=float)
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2 or len(self.bounds) == 0:
            raise ValueError("Bounds must be a non-empty sequence of (lower, upper) pairs.")
        if not np.all(np.isfinite(self.bounds)) or np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise ValueError("Every planning lower bound must be finite and less than its upper bound.")
        if step_size <= 0 or edge_resolution <= 0 or max_iterations < 1 or not 0 <= goal_bias <= 1:
            raise ValueError("Invalid RRT planning parameters.")
        self.dimension = len(self.bounds)
        self.collision_free = collision_free or (lambda _configuration: True)
        self.step_size = float(step_size)
        self.edge_resolution = float(edge_resolution)
        self.max_iterations = int(max_iterations)
        self.goal_bias = float(goal_bias)
        self.rng = np.random.default_rng(seed)
        self.last_iterations = 0
        self.last_path_cost = float("inf")

    def _validate_configuration(self, configuration: np.ndarray) -> np.ndarray:
        vector = np.asarray(configuration, dtype=float)
        if vector.shape != (self.dimension,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"Configuration must be a finite vector with {self.dimension} values.")
        if np.any(vector < self.bounds[:, 0]) or np.any(vector > self.bounds[:, 1]):
            raise ValueError("Configuration lies outside the planning bounds.")
        return vector

    def _edge_is_free(self, start: np.ndarray, end: np.ndarray) -> bool:
        distance = float(np.linalg.norm(end - start))
        samples = max(2, int(np.ceil(distance / self.edge_resolution)) + 1)
        for fraction in np.linspace(0.0, 1.0, samples):
            if not self.collision_free(start + fraction * (end - start)):
                return False
        return True

    @staticmethod
    def _reconstruct(nodes: list[np.ndarray], parents: list[int], index: int) -> np.ndarray:
        path = []
        while index >= 0:
            path.append(nodes[index])
            index = parents[index]
        return np.asarray(path[::-1], dtype=float)

    def _smooth(self, path: np.ndarray, attempts: int = 80) -> np.ndarray:
        if len(path) <= 2:
            return path
        result = [point.copy() for point in path]
        for _ in range(attempts):
            if len(result) <= 2:
                break
            first, second = sorted(self.rng.choice(len(result), size=2, replace=False).tolist())
            if second <= first + 1:
                continue
            if self._edge_is_free(result[first], result[second]):
                result = result[: first + 1] + result[second:]
        return np.asarray(result, dtype=float)

    def _sample(self, goal: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.goal_bias:
            return goal.copy()
        return self.rng.uniform(self.bounds[:, 0], self.bounds[:, 1])

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        start_vector = self._validate_configuration(start)
        goal_vector = self._validate_configuration(goal)
        if not self.collision_free(start_vector) or not self.collision_free(goal_vector):
            raise ValueError("Start and goal configurations must be collision-free.")
        if np.linalg.norm(goal_vector - start_vector) <= 1e-12:
            self.last_iterations = 0
            self.last_path_cost = 0.0
            return np.vstack([start_vector, goal_vector])
        if self._edge_is_free(start_vector, goal_vector):
            path = np.vstack([start_vector, goal_vector])
            self.last_iterations = 0
            self.last_path_cost = float(np.linalg.norm(goal_vector - start_vector))
            return path

        nodes = [start_vector]
        parents = [-1]
        for iteration in range(1, self.max_iterations + 1):
            sample = self._sample(goal_vector)
            nearest_index = int(np.argmin([np.linalg.norm(node - sample) for node in nodes]))
            nearest = nodes[nearest_index]
            direction = sample - nearest
            distance = float(np.linalg.norm(direction))
            if distance <= 1e-12:
                continue
            candidate = nearest + direction / distance * min(self.step_size, distance)
            if not self.collision_free(candidate) or not self._edge_is_free(nearest, candidate):
                continue
            nodes.append(candidate)
            parents.append(nearest_index)
            candidate_index = len(nodes) - 1
            if np.linalg.norm(candidate - goal_vector) <= self.step_size and self._edge_is_free(candidate, goal_vector):
                nodes.append(goal_vector.copy())
                parents.append(candidate_index)
                path = self._smooth(self._reconstruct(nodes, parents, len(nodes) - 1))
                self.last_iterations = iteration
                self.last_path_cost = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
                return path
        self.last_iterations = self.max_iterations
        raise RuntimeError(f"RRT did not find a path after {self.max_iterations} iterations.")
