"""S3. Single-exposure storage, content recall and residual-prioritized sleep."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass
class Episode:
    frames: Tensor
    actions: Tensor
    key: np.ndarray
    surprise: float
    residual: float
    outcomes: np.ndarray | None = None


class Memory:
    def __init__(self, capacity: int = 64):
        if capacity < 1:
            raise ValueError("memory needs positive capacity")
        self.items: list[Episode] = []
        self.capacity = capacity
        self.baseline: float | None = None

    def write(self, item: Episode) -> bool:
        old = self.baseline
        self.baseline = item.surprise if old is None else 0.9 * old + 0.1 * item.surprise
        if old is not None and item.surprise <= old:
            return False
        if len(self.items) == self.capacity:
            # FIFO avoids retaining stale, irreducible outliers forever.
            self.items.pop(0)
        self.items.append(item)
        return True

    def recall(self, key: np.ndarray) -> tuple[Episode, float] | None:
        if not self.items:
            return None
        distances = np.square(np.stack([e.key for e in self.items]) - key).mean(axis=1)
        i = int(np.argmin(distances))
        return self.items[i], float(distances[i])

    def sample(self, rng: np.random.Generator, k: int) -> list[Episode]:
        if not self.items:
            return []
        priority = np.sqrt([max(e.residual, 1e-7) for e in self.items])
        idx = rng.choice(len(self.items), size=k, p=priority / priority.sum())
        return [self.items[int(i)] for i in idx]


def batch(items: list[Episode]) -> tuple[Tensor, Tensor]:
    return torch.stack([e.frames for e in items]), torch.stack([e.actions for e in items])
