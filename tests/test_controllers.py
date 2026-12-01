import pytest

from roboarm_x.controllers.pid_controller import PIDController


def test_pid_controller_outputs_toward_positive_error():
    controller = PIDController(kp=2.0, ki=0.0, kd=0.0)
    assert controller.compute(1.0, 0.0, 0.01) == pytest.approx(2.0)


def test_pid_controller_respects_output_limit():
    controller = PIDController(kp=100.0, output_limit=5.0)
    assert controller.compute(1.0, 0.0, 0.01) == pytest.approx(5.0)


def test_pid_controller_rejects_invalid_dt():
    with pytest.raises(ValueError):
        PIDController().compute(1.0, 0.0, 0.0)
