"""S1. Local predictive coding with error events and a short reflex loop."""

from __future__ import annotations

import numpy as np


class DeltaSpikes:
    """Send integer bursts only for out-of-band prediction errors.

    Both ends extrapolate from the same reconstruction. The discarded remainder
    persists as an error on subsequent frames. This is a discrete simulation,
    not a model of energy consumption on spiking hardware.
    """

    def __init__(self, threshold: float = 0.055, leak: float = 0.45):
        if threshold <= 0 or not 0 <= leak < 1:
            raise ValueError("invalid threshold or leak")
        self.threshold = threshold
        self.leak = leak
        self.value: np.ndarray | None = None
        self.velocity: np.ndarray | None = None

    def read(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(observation, dtype=np.float32)
        if self.value is None:
            self.value = np.zeros_like(x)
            self.velocity = np.zeros_like(x)
        if x.shape != self.value.shape or not np.isfinite(x).all():
            raise ValueError("changing sensor shape or non-finite data")
        pred = self.value + self.leak * self.velocity
        events = np.trunc((x - pred) / self.threshold).astype(np.int32)
        nxt = pred + self.threshold * events.astype(np.float32)
        self.velocity = nxt - self.value
        self.value = nxt
        return nxt.copy(), events


def limit_reflex(position: np.ndarray, velocity: np.ndarray, control: np.ndarray) -> np.ndarray:
    """Brake a component heading into a mechanical stop."""
    at_limit = (np.abs(position) > 0.82) & (position * velocity > 0)
    return np.where(at_limit, -np.sign(position), control).astype(np.float32)
