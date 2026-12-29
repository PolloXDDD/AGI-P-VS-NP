"""One-step expected free energy and a capacity-limited global workspace (S6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, xlogy


def entropy(p: np.ndarray) -> np.ndarray:
    return -xlogy(p, p) - xlogy(1.0 - p, 1.0 - p)


def beta_gain(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mutual information in one Bernoulli observation of a Beta random bias."""
    total = a + b
    p = a / total
    return np.maximum(
        entropy(p) + p * digamma(a + 1) + (1 - p) * digamma(b + 1) - digamma(total + 1), 0
    )


def test_gain(prior: float, sensitivity: np.ndarray, false_alarm: np.ndarray) -> np.ndarray:
    """I(H ; outcome | action). High entropy alone need not make a test informative."""
    return np.maximum(
        entropy(prior * sensitivity + (1 - prior) * false_alarm)
        - prior * entropy(sensitivity)
        - (1 - prior) * entropy(false_alarm),
        0,
    )


def efe(gain: np.ndarray, success: np.ndarray, preferred: float = 0.5) -> np.ndarray:
    """Expected negative log preference less information gain, in nats."""
    if not 0 < preferred < 1:
        raise ValueError("the preference distribution must have full support")
    return -gain - success * np.log(preferred) - (1.0 - success) * np.log1p(-preferred)


class Dynamics:
    """Bayesian linear regression for the change of each latent coordinate.

    Each action has its own Gaussian posterior with shared covariance across
    output coordinates. Unit observation noise and independent output heads.
    """

    def __init__(self, actions: int, width: int):
        self.width = width
        self.cov = np.stack([np.eye(width + 1) for _ in range(actions)])
        self.mean = np.zeros((actions, width + 1, width))

    @staticmethod
    def features(z: np.ndarray) -> np.ndarray:
        return np.r_[1.0, z.astype(float) / np.sqrt(len(z))]

    def predict(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.features(z)
        variance = x @ (self.cov @ x).T
        # Information in nats per output coordinate.
        return np.einsum("i,aij->aj", x, self.mean), 0.5 * np.log1p(variance)

    def observe(self, z: np.ndarray, action: int, following: np.ndarray) -> None:
        x = self.features(z)
        k = self.cov[action] @ x
        scale = 1.0 + x @ k
        residual = following - z - x @ self.mean[action]
        self.mean[action] += np.outer(k, residual) / scale
        self.cov[action] -= np.outer(k, k) / scale


@dataclass(frozen=True)
class Bid:
    origin: str
    gain: np.ndarray
    variance: float

    @property
    def precision(self) -> float:
        if self.variance <= 0 or not np.isfinite(self.variance):
            raise ValueError("uncertainty must be finite and positive")
        return 1.0 / self.variance


class Workspace:
    def __init__(self, capacity: int = 2):
        if capacity < 1:
            raise ValueError("empty workspace")
        self.capacity = capacity
        self.broadcast: tuple[Bid, ...] = ()

    def deliberate(self, bids: list[Bid]) -> np.ndarray:
        if not bids:
            raise ValueError("at least one bid is required")
        self.broadcast = tuple(sorted(bids, key=lambda b: -b.precision)[: self.capacity])
        gain = np.stack([b.gain for b in self.broadcast])
        if not np.isfinite(gain).all():
            raise ValueError("non-finite information gain")
        return np.average(gain, axis=0, weights=[b.precision for b in self.broadcast])
