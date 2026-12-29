"""S4 and S5: reusable transformation types, soft alignment and projection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor


class Operators:
    """Open vocabulary of recurring latent displacements, fitted online."""

    def __init__(self, threshold: float = 0.73):
        self.threshold = threshold
        self.prototypes: list[np.ndarray] = []
        self.counts: list[int] = []

    @staticmethod
    def feature(delta: np.ndarray) -> np.ndarray:
        # A bias component keeps near-zero motion in a common cluster.
        extended = np.r_[np.asarray(delta, dtype=np.float64), 0.1 * np.sqrt(len(delta))]
        return extended / np.linalg.norm(extended)

    def identify(self, delta: np.ndarray, *, learn: bool = True) -> int:
        f = self.feature(delta)
        if self.prototypes:
            centroids = np.stack(self.prototypes)
            similarities = (centroids @ f) / np.linalg.norm(centroids, axis=1)
            best = int(similarities.argmax())
            if similarities[best] >= self.threshold:
                if learn:
                    self.counts[best] += 1
                    self.prototypes[best] += (f - self.prototypes[best]) / self.counts[best]
                return best
        if not learn:
            return -1
        self.prototypes.append(f)
        self.counts.append(1)
        return len(self.prototypes) - 1


@dataclass(frozen=True, order=True)
class Edge:
    src: int
    kind: int
    dst: int


@dataclass
class Schema:
    anchors: Tensor
    edges: tuple[Edge, ...]
    roles: tuple[int, ...] = ()

    def __post_init__(self):
        n = len(self.anchors)
        if n == 0 or self.anchors.ndim != 2:
            raise ValueError("need a nonempty set of vector anchors")
        if not self.roles:
            self.roles = (0,) * n
        if len(self.roles) != n or any(
            min(e.src, e.dst) < 0 or max(e.src, e.dst) >= n for e in self.edges
        ):
            raise ValueError("invalid schema")

    def signature(self) -> Counter:
        return Counter(e.kind for e in self.edges)

    def adjacency(self, types: list[int]) -> Tensor:
        n = len(self.anchors)
        adjacency = self.anchors.new_zeros((len(types), n, n))
        indices = {kind: i for i, kind in enumerate(types)}
        for edge in self.edges:
            adjacency[indices[edge.kind], edge.src, edge.dst] = 1
        return adjacency


def retrieve(sources: list[Schema], target: Schema, limit: int = 3) -> list[Schema]:
    """Shortlist by typed-edge overlap before the more expensive alignment."""
    target_counts = target.signature()

    def similarity(s: Schema) -> float:
        counts = s.signature()
        return (counts & target_counts).total() / max(1, (counts | target_counts).total())

    return sorted(reversed(sources), key=similarity, reverse=True)[:limit]


def transport(logits: Tensor, iterations: int = 24) -> Tensor:
    """Log-space Sinkhorn updates, with row mass 1 and uniform column mass."""
    n, m = logits.shape
    log_mass = float(np.log(n / m))
    for _ in range(iterations):
        logits = logits - logits.logsumexp(1, keepdim=True)
        logits = logits - logits.logsumexp(0, keepdim=True) + log_mass
    return logits.exp()


def align(
    source: Schema,
    target: Schema,
    beta: float = 0.1,
    temperature: float = 0.18,
    rounds: int = 3,
) -> tuple[Tensor, Tensor]:
    """Entropic relaxation of the relational objective in equation (5).

    The surface cosine has a *negative* sign. Discrete decoding happens only
    in project(), outside the differentiable alignment.
    """
    if temperature <= 0 or beta < 0:
        raise ValueError("invalid alignment parameters")
    a, b = source.anchors, target.anchors
    if any(
        source.roles.count(r) * len(b) != target.roles.count(r) * len(a)
        for r in set(source.roles + target.roles)
    ):
        raise ValueError("incompatible role marginals")
    feasible = torch.tensor(source.roles, device=a.device)[:, None] == torch.tensor(
        target.roles, device=a.device
    )
    surface = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    types = sorted(source.signature() | target.signature())
    left, right = source.adjacency(types), target.adjacency(types)

    def degrees(x: Tensor) -> Tensor:
        return F.normalize(torch.cat([x.sum(1), x.sum(2)], 0).T, dim=1)

    support = degrees(left) @ degrees(right).T
    base = support - beta * surface
    affinity = base
    for _ in range(rounds + 1):
        coupling = transport((affinity / temperature).masked_fill(~feasible, -torch.inf))
        incoming = left.transpose(1, 2) @ coupling @ right
        outgoing = left @ coupling @ right.transpose(1, 2)
        relations = (incoming + outgoing).sum(0)
        affinity = base + relations / max(1, len(target.edges) / len(b))
    score = (coupling * (0.5 * relations - beta * surface)).sum() / len(a)
    return coupling, score


@dataclass(frozen=True)
class Projection:
    edge: Edge
    confidence: float


def project(source: Schema, target: Schema, coupling: Tensor) -> list[Projection]:
    """Decode an injective partial match and return only unobserved pairs."""
    p = coupling.detach().cpu().numpy()
    rows, cols = linear_sum_assignment(-p)
    match = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    known = {(e.src, e.dst) for e in target.edges}
    guesses = []
    for e in source.edges:
        if e.src not in match or e.dst not in match:
            continue
        i, j = match[e.src], match[e.dst]
        if (i, j) in known:
            continue
        confidence = float(np.sqrt(p[e.src, i] * p[e.dst, j]))
        guesses.append(Projection(Edge(i, e.kind, j), confidence))
    return sorted(guesses, key=lambda h: -h.confidence)


def extrapolate(sources: list[Schema], target: Schema) -> list[Projection]:
    best: list[Projection] = []
    best_score = -np.inf
    for source in retrieve(sources, target):
        coupling, score = align(source, target)
        guesses = project(source, target, coupling)
        if guesses and float(score.detach()) > best_score:
            best_score = float(score.detach())
            best = guesses
    return best
