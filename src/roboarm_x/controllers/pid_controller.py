from __future__ import annotations

from math import isfinite

from roboarm_x.controllers.controller import Controller


class PIDController(Controller):
    """Discrete PID controller with integral clamping and derivative filtering."""

    def __init__(
        self,
        kp: float = 2.0,
        ki: float = 0.0,
        kd: float = 0.08,
        output_limit: float = 100.0,
        integral_limit: float = 20.0,
        derivative_alpha: float = 0.15,
    ) -> None:
        if any(not isfinite(value) for value in (kp, ki, kd, output_limit, integral_limit, derivative_alpha)):
            raise ValueError("PID parameters must be finite.")
        if min(kp, ki, kd) < 0 or output_limit <= 0 or integral_limit <= 0 or not 0 <= derivative_alpha <= 1:
            raise ValueError("Invalid PID gains or limits.")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.derivative_alpha = derivative_alpha
        self._integral = 0.0
        self._previous_error: float | None = None
        self._filtered_derivative = 0.0

    def compute(self, setpoint: float, measurement: float, dt: float) -> float:
        if dt <= 0 or not isfinite(dt):
            raise ValueError("Controller time step must be positive and finite.")
        error = setpoint - measurement
        self._integral = max(-self.integral_limit, min(self.integral_limit, self._integral + error * dt))
        derivative = 0.0 if self._previous_error is None else (error - self._previous_error) / dt
        alpha = self.derivative_alpha
        self._filtered_derivative = alpha * derivative + (1 - alpha) * self._filtered_derivative
        self._previous_error = error
        output = self.kp * error + self.ki * self._integral + self.kd * self._filtered_derivative
        return max(-self.output_limit, min(self.output_limit, output))

    def reset(self) -> None:
        self._integral = 0.0
        self._previous_error = None
        self._filtered_derivative = 0.0
