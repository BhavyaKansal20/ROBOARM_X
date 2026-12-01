import numpy as np
import pytest

from roboarm_x.planning.rrt import RRTPlanner
from roboarm_x.planning.rrt_star import RRTStarPlanner


@pytest.mark.parametrize("planner_class", [RRTPlanner, RRTStarPlanner])
def test_sampling_planner_finds_collision_free_path(planner_class):
    planner = planner_class(
        bounds=[(-1.0, 1.0), (-1.0, 1.0)],
        collision_free=lambda point: not (abs(point[0]) < 0.12 and abs(point[1]) < 0.45),
        step_size=0.16,
        edge_resolution=0.02,
        max_iterations=2500,
        goal_bias=0.2,
        seed=11,
    )
    start = np.array([-0.8, 0.0])
    goal = np.array([0.8, 0.0])
    path = planner.plan(start, goal)
    assert np.allclose(path[0], start)
    assert np.allclose(path[-1], goal)
    assert all(planner._edge_is_free(a, b) for a, b in zip(path[:-1], path[1:]))


def test_sampling_planner_rejects_collision_at_start():
    planner = RRTPlanner([(-1, 1)], collision_free=lambda point: point[0] >= 0)
    with pytest.raises(ValueError):
        planner.plan(np.array([-0.5]), np.array([0.5]))
