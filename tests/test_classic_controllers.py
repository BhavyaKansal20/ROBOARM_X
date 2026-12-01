import numpy as np
import pytest

from roboarm_x.controllers.classic_controllers import (
    ComputedTorqueController,
    PDController,
    PIController,
    PController,
)


def test_p_pi_pd_controllers_share_pid_interface():
    assert PController(kp=3.0).compute(1.0, 0.0, 0.01) == pytest.approx(3.0)
    assert PIController(kp=1.0, ki=0.5).compute(1.0, 0.0, 1.0) == pytest.approx(1.5)
    assert PDController(kp=1.0, kd=0.1).compute(1.0, 0.0, 0.01) == pytest.approx(1.0)


def test_computed_torque_uses_mass_coriolis_and_gravity_terms():
    controller = ComputedTorqueController(kp=2.0, kd=0.0)
    torque = controller.compute(
        reference_position=np.array([1.0]),
        actual_position=np.array([0.0]),
        reference_velocity=np.array([0.0]),
        actual_velocity=np.array([0.0]),
        reference_acceleration=np.array([0.0]),
        mass_matrix=np.array([[3.0]]),
        coriolis=np.array([0.5]),
        gravity=np.array([1.0]),
    )
    assert torque == pytest.approx([7.5])


def test_computed_torque_rejects_dimension_mismatch():
    controller = ComputedTorqueController()
    with pytest.raises(ValueError):
        controller.compute([1, 0], [0], [0], [0], [0], [[1]], [0], [0])
