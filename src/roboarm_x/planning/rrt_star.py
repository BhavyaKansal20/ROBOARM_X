from __future__ import annotations

import numpy as np

from roboarm_x.planning.rrt import RRTPlanner


class RRTStarPlanner(RRTPlanner):
    """RRT* with cost-based parent selection and local rewiring."""

    def __init__(self, *args, neighbourhood_radius: float = 0.55, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if neighbourhood_radius <= 0:
            raise ValueError("Neighbourhood radius must be positive.")
        self.neighbourhood_radius = float(neighbourhood_radius)

    def _update_descendants(
        self,
        node_index: int,
        nodes: list[np.ndarray],
        parents: list[int],
        costs: list[float],
        children: list[set[int]],
    ) -> None:
        for child in children[node_index]:
            costs[child] = costs[node_index] + float(np.linalg.norm(nodes[child] - nodes[node_index]))
            self._update_descendants(child, nodes, parents, costs, children)

    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        start_vector = self._validate_configuration(start)
        goal_vector = self._validate_configuration(goal)
        if not self.collision_free(start_vector) or not self.collision_free(goal_vector):
            raise ValueError("Start and goal configurations must be collision-free.")
        if self._edge_is_free(start_vector, goal_vector):
            self.last_iterations = 0
            self.last_path_cost = float(np.linalg.norm(goal_vector - start_vector))
            return np.vstack([start_vector, goal_vector])

        nodes = [start_vector]
        parents = [-1]
        costs = [0.0]
        children: list[set[int]] = [set()]
        best_goal_index: int | None = None
        best_goal_cost = float("inf")

        for iteration in range(1, self.max_iterations + 1):
            sample = self._sample(goal_vector)
            distances = np.asarray([np.linalg.norm(node - sample) for node in nodes])
            nearest_index = int(np.argmin(distances))
            nearest = nodes[nearest_index]
            direction = sample - nearest
            distance = float(np.linalg.norm(direction))
            if distance <= 1e-12:
                continue
            candidate = nearest + direction / distance * min(self.step_size, distance)
            if not self.collision_free(candidate) or not self._edge_is_free(nearest, candidate):
                continue

            neighbour_indices = [
                index for index, node in enumerate(nodes)
                if np.linalg.norm(node - candidate) <= self.neighbourhood_radius
            ]
            parent_index = nearest_index
            parent_cost = costs[nearest_index] + float(np.linalg.norm(candidate - nearest))
            for index in neighbour_indices:
                edge_cost = costs[index] + float(np.linalg.norm(candidate - nodes[index]))
                if edge_cost < parent_cost and self._edge_is_free(nodes[index], candidate):
                    parent_index, parent_cost = index, edge_cost

            nodes.append(candidate)
            parents.append(parent_index)
            costs.append(parent_cost)
            children.append(set())
            candidate_index = len(nodes) - 1
            children[parent_index].add(candidate_index)

            for index in neighbour_indices:
                if index == parent_index or index == 0:
                    continue
                new_cost = parent_cost + float(np.linalg.norm(nodes[index] - candidate))
                if new_cost + 1e-10 < costs[index] and self._edge_is_free(candidate, nodes[index]):
                    old_parent = parents[index]
                    children[old_parent].discard(index)
                    parents[index] = candidate_index
                    children[candidate_index].add(index)
                    costs[index] = new_cost
                    self._update_descendants(index, nodes, parents, costs, children)

            if np.linalg.norm(candidate - goal_vector) <= self.step_size and self._edge_is_free(candidate, goal_vector):
                candidate_goal_cost = costs[candidate_index] + float(np.linalg.norm(candidate - goal_vector))
                if candidate_goal_cost < best_goal_cost:
                    best_goal_cost = candidate_goal_cost
                    best_goal_index = candidate_index

        self.last_iterations = self.max_iterations
        if best_goal_index is None:
            raise RuntimeError(f"RRT* did not find a path after {self.max_iterations} iterations.")
        nodes.append(goal_vector.copy())
        parents.append(best_goal_index)
        path = self._smooth(self._reconstruct(nodes, parents, len(nodes) - 1))
        self.last_path_cost = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        return path
