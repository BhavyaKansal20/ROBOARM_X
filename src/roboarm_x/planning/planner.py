from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class MotionPlanner(ABC):
    @abstractmethod
    def plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        raise NotImplementedError
