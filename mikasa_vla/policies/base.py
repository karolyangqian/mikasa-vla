"""Frozen Policy interface shared by both DL and Classical sub-teams."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BasePolicy(ABC):
    """Canonical policy contract for MIKASA-VLA Same-Scenario evaluation.

    All policies (C-Priv, C-CV, V-Naive, V-Naive+Int, V-Guided) MUST implement
    this interface so `scripts/evaluate.py` runs every method identically.
    """

    name: str = "base"
    uses_integral_compensator: bool = False
    uses_privileged_info: bool = False

    @abstractmethod
    def reset(self, scenario_info: dict[str, Any] | None = None) -> None:
        """Reset internal planner/controller/chunk state at episode start."""

    @abstractmethod
    def act(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> np.ndarray:
        """Return 8-D action `[x1, y1, z1, x2, y2, z2, l1, l2]` at 10 Hz."""
