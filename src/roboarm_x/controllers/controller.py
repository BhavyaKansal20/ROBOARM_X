from __future__ import annotations

from abc import ABC, abstractmethod


class Controller(ABC):
    """Common interface for interchangeable joint controllers."""

    @abstractmethod
    def compute(self, setpoint: float, measurement: float, dt: float) -> float:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError
