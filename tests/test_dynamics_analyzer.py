import numpy as np

from roboarm_x.physics.dynamics import PyBulletDynamicsAnalyzer


class FakeDynamicsBackend:
    def mass_matrix(self):
        return [[2.0, 0.0], [0.0, 3.0]]

    def coriolis_centrifugal(self):
        return [0.1, 0.2]

    def gravity_compensation(self):
        return [1.0, 2.0]

    def inverse_dynamics(self, accelerations, velocities=None):
        return [2.1, 5.2]


def test_dynamics_analyzer_returns_consistent_snapshot():
    snapshot = PyBulletDynamicsAnalyzer(FakeDynamicsBackend()).evaluate([0.5, 0.5])
    assert snapshot.mass_matrix.shape == (2, 2)
    assert np.allclose(snapshot.gravity, [1.0, 2.0])
    assert np.allclose(snapshot.inverse_dynamics_torque, [2.1, 5.2])
    assert not snapshot.mass_matrix.flags.writeable
