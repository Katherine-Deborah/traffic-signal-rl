"""Picks a phase uniformly at random: the floor any useful controller must beat."""

import numpy as np


class RandomController:
    def __init__(self, num_phases: int, seed: int = 0) -> None:
        self.num_phases = num_phases
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def select_action(self, state=None, explore: bool = False) -> int:
        return int(self._rng.integers(self.num_phases))
