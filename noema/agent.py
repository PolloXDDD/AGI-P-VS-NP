"""A bounded perception, inference, intervention and consolidation loop."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from .analogy import Edge, Operators, Projection, Schema, extrapolate
from .inference import Bid, Dynamics, Workspace, beta_gain, efe, test_gain
from .memory import Episode, Memory, batch
from .prediction import ACTIONS, SLOTS, WIDTH, JEPA
from .sensors import DeltaSpikes


@dataclass(frozen=True)
class Settings:
    seed: int = 7
    replay: bool = True
    analogy: bool = True
    capacity: int = 48
    updates: int = 4
    lr: float = 0.0015
    workspace: int = 2

    def __post_init__(self):
        if self.updates < 1 or self.lr <= 0:
            raise ValueError("invalid optimizer settings")


@dataclass
class Trial:
    origin: str
    kind: int
    action: int
    slot: int
    confidence: float
    observed: int

    @property
    def confirmed(self) -> bool:
        return self.kind == self.observed


@dataclass
class Context:
    sensor: DeltaSpikes = field(default_factory=DeltaSpikes)
    frames: list[Tensor] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    states: list[Tensor] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    transitions: dict[tuple[int, int], int] = field(default_factory=dict)
    slots: Tensor | None = None
    spikes: int = 0
    bids: Counter = field(default_factory=Counter)
    experiments: list[Trial] = field(default_factory=list)
    guess: Projection | None = None
    tick: int = -1

    def schema(self) -> Schema:
        # The first nine nodes are intervention ports. The remaining nodes
        # are S2 slots. Their cross-domain identities are not assumed stable.
        ports = torch.eye(ACTIONS, WIDTH)
        return Schema(
            torch.cat([ports, self.slots]),
            tuple(Edge(a, k, ACTIONS + j) for (a, j), k in self.transitions.items()),
            (0,) * ACTIONS + (1,) * SLOTS,
        )


class Agent:
    def __init__(self, config: Settings = Settings()):
        self.config = config
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.model = JEPA()
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=config.lr
        )
        self.dynamics = Dynamics(ACTIONS, WIDTH)
        self.memory = Memory(config.capacity)
        self.operators = Operators()
        self.schemas: list[Schema] = []
        self.workspace = Workspace(config.workspace)
        self.episodes = 0
        self.steps = 0
        self.onehot = torch.eye(ACTIONS)

    @torch.no_grad()
    def begin(self, observation: np.ndarray) -> Context:
        c = Context()
        frame, events = c.sensor.read(observation)
        c.spikes += int(np.count_nonzero(events))
        x = torch.from_numpy(frame)
        z, slots = self.model.sense(x)
        c.frames.append(x)
        c.states.append(z)
        c.slots = slots
        return c

    def _recall(self, z: np.ndarray) -> Bid | None:
        recall = self.memory.recall(z)
        if recall is None:
            return None
        item, distance = recall
        actions = item.actions.argmax(-1).numpy()
        positives = np.bincount(actions[item.outcomes], minlength=ACTIONS)
        negatives = np.bincount(actions[~item.outcomes], minlength=ACTIONS)
        gain = beta_gain(positives + 1, negatives + 1)
        return Bid("S3", gain, 1.0 + distance)

    @torch.no_grad()
    def _analogy(self, c: Context) -> Bid | None:
        if not self.config.analogy or not self.schemas or len(c.transitions) < 2 * SLOTS:
            return None
        if len(c.transitions) == ACTIONS * SLOTS:
            return None
        if c.guess is None and c.tick != len(c.transitions):
            candidates = extrapolate(self.schemas, c.schema())
            c.tick = len(c.transitions)
            c.guess = next((p for p in candidates if p.edge.src < ACTIONS <= p.edge.dst), None)
        if c.guess is None:
            return None
        confidence = c.guess.confidence
        sensitivity = np.full(ACTIONS, 0.5)
        sensitivity[c.guess.edge.src] += 0.49 * np.sqrt(confidence)
        # A proposed relation can only be tested by its corresponding intervention.
        gain = test_gain(0.5, sensitivity, 1 - sensitivity)
        return Bid("S5", gain, 1.5 - confidence)

    @torch.no_grad()
    def consider(self, c: Context) -> tuple[np.ndarray, np.ndarray]:
        z = c.states[-1].numpy()
        delta, gain = self.dynamics.predict(z)
        bids = [Bid("S2", gain, float(np.exp(2 * gain).mean()))]
        for proposal in (self._recall(z), self._analogy(c)):
            if proposal is not None:
                bids.append(proposal)
        information = self.workspace.deliberate(bids)
        c.bids.update(b.origin for b in self.workspace.broadcast)
        return information, delta

    def choose(self, c: Context) -> int:
        information, _ = self.consider(c)
        # Uniform pragmatic prior for free play. Randomness only breaks ties.
        cost = efe(information, np.full(ACTIONS, 0.5))
        return int(self.rng.choice(np.flatnonzero(cost <= cost.min() + 1e-10)))

    @torch.no_grad()
    def observe(self, c: Context, action: int, observation: np.ndarray) -> None:
        frame, events = c.sensor.read(observation)
        c.spikes += int(np.count_nonzero(events))
        x = torch.from_numpy(frame)
        z, slots = self.model.sense(x)
        previous = c.states[-1]
        c.errors.append(self.model.error(previous, self.onehot[action], x))
        self.dynamics.observe(previous.numpy(), action, z.numpy())
        for j, change in enumerate((slots - c.slots).numpy()):
            kind = self.operators.identify(change)
            c.transitions[(action, j)] = kind
        if c.guess is not None and c.guess.edge.src == action:
            edge = c.guess.edge
            j = edge.dst - ACTIONS
            source = (
                "broadcast" if any(b.origin == "S5" for b in self.workspace.broadcast) else "other"
            )
            c.experiments.append(
                Trial(source, edge.kind, action, j, c.guess.confidence, c.transitions[(action, j)])
            )
            c.guess = None
        c.frames.append(x)
        c.states.append(z)
        c.actions.append(action)
        c.slots = slots
        self.steps += 1

    def consolidate(self, c: Context) -> dict:
        """Replay difficult trajectories and bind a schema to the episode."""
        states = torch.stack(c.states).numpy()
        episode = Episode(
            torch.stack(c.frames),
            self.onehot[c.actions],
            states.mean(0),
            float(np.quantile(c.errors, 0.90)),
            float(np.mean(c.errors)),
            np.diff(states[:, 0]) > 0,
        )
        losses = []
        for _ in range(self.config.updates):
            recalled = self.memory.sample(self.rng, 2)
            examples = [episode, *recalled] if recalled else [episode] * 3
            loss = self.model.loss(*batch(examples))
            self.optimizer.zero_grad(set_to_none=True)
            loss.objective.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.model.update_target()
            for item, error in zip(examples, loss.errors.detach(), strict=True):
                item.residual = float(error.mean())
            losses.append(float(loss.objective.detach()))
        written = self.config.replay and self.memory.write(episode)
        if self.config.analogy:
            self.schemas.append(c.schema())
            self.schemas = self.schemas[-self.config.capacity :]
        self.episodes += 1
        return {
            "episode": self.episodes,
            "steps": self.steps,
            "objective": float(np.mean(losses)),
            "prediction_mse": float(np.mean(c.errors)),
            "latent_std": float(loss.std.detach()),
            "event_fraction": c.spikes / episode.frames.numel(),
            "wrote_memory": written,
            "memory_size": len(self.memory.items),
            "types": len(self.operators.counts),
            "bids": dict(c.bids),
            "experiments": [vars(t) for t in c.experiments],
        }
