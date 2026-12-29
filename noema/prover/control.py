"""Encode Lean states as events and choose tactic experiments by expected free energy."""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from ..agent import Agent
from ..inference import beta_gain, efe
from ..world import GRID
from .tasks import Move


def target(goal: str) -> str:
    return goal.rsplit("⊢ ", 1)[-1].strip()


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w'.]+|[^\s\w]", text)


def shape(goal: str) -> str:
    words = tokens(target(goal))
    if "↔" in words:
        return "iff"
    if "∧" in words and words[0] not in ("∃", "∀"):
        return "and"
    return words[0] if words else "empty"


def signal(goals: list[str], last: int) -> np.ndarray:
    """A lossy sensor map of syntax, context, pending goals and Lean feedback.

    The two spatial channels are shared with the playground. The remaining six
    channels encode token frequencies in the target, hypotheses, other goals,
    connective counts, proof size and the most recent transition status.
    """
    field = np.zeros((len(GRID), 8), np.float32)
    field[:, :2] = GRID
    for i, goal in enumerate(goals):
        context, _, conclusion = goal.partition("⊢")
        for j, fragment in enumerate((conclusion, context)):
            for token in tokens(fragment):
                idx = zlib.crc32(token.encode()) % len(GRID)
                field[idx, 2 + j if i == 0 else 4] += 0.5
                if token in ("∀", "∃", "→", "¬", "∧", "∨", "↔", "="):
                    field[idx, 5] += 0.5
    field[:, 2:6] = np.tanh(field[:, 2:6])
    field[:, 6] = np.tanh(sum(map(len, goals)) / 300)
    field[:, 7] = last
    return field


@dataclass
class Node:
    number: int
    goals: list[str]
    path: tuple[int, ...]
    attempted: set[int] = field(default_factory=set)
    visits: int = 0
    closed: int = 0
    focused: bool = False

    def priority(self) -> float:
        # Iterative widening. Revisit siblings after trying promising children.
        if self.focused:
            return (
                0.38 * len(self.path)
                + 0.56 * self.visits
                + 0.27 * len(self.goals)
                - 1.9 * min(2, self.closed)
                + 0.52 * self.goals[0].count("?")
            )
        return 0.52 * len(self.path) + 0.57 * self.visits + 0.35 * len(self.goals)


def plausibility(move: Move, goal: str) -> float:
    """Weak syntactic priors only. A legal action is never a proof until checked."""
    t, f = move.text, move.family
    s, g = shape(goal), target(goal)
    context = goal.partition("⊢")[0]
    if t == "assumption":
        return 1 if f": {g}\n" in context else 0.02
    if t == "rfl":
        return 0.65 if "=" in g or s == "iff" else 0
    if t == "contradiction":
        return 0.5 if "¬" in context else 0
    if f == 1:
        return 0.78 if s in {"∀", "¬"} or "→" in g or s == "P_ne_NP" else 0.02
    if f == 2:
        return 0.94 if (t == "constructor" and s in {"and", "iff"}) or "∨" in g else 0
    if f == 3:
        return 0.32 if t == "simp_all" else 0.08
    if f == 4:
        return 0.53 if t == "solve_by_elim" else (0.22 if t == "grind" else 0.01)
    if t in ("exfalso", "apply Classical.byContradiction"):
        return 0.04
    if f == 5:
        name = t.split()[1].lstrip("(").split(".")[0]
        if name.startswith("h") and not re.search(rf"\b{re.escape(name)}\s*:", context):
            return 0
        if s == "False" and re.search(rf"{re.escape(name)} : ¬", context):
            return 0.91
        return 0.43 if not name.startswith("h") else 0.32
    if f == 6:
        return 0.32 if t.split()[-1] + " :" in context else 0
    if f == 7:
        if t.startswith("unfold"):
            return 0.65 if t.split()[1] in tokens(g) else 0
        return 0.69 if "←" not in t else 0.55
    if f == 8:
        if s in ("∃", "InNP", "InP", "InPRel", "InNPRel", "diagonal"):
            term = t.removeprefix("exists ")
            return 0.88 if term in tokens(goal) else 0.65
        return 0
    return 0.15


def relevance(move: Move, goal: str, node: Node, index: int) -> float:
    t, g = move.text, target(goal)
    context = goal.partition("⊢")[0]
    if t.startswith(("have ", "obtain ")):
        if index in node.path or any(
            k in t and k + " :" not in context for k in ("fact0", "fact1") if ":= " + k in t
        ):
            return 0.0
        if t.startswith("obtain") and t.split()[-1] in ("h", "h1", "fact0", "fact1"):
            return 0.89 if re.search(r"\b" + t.split()[-1] + r" : (∃|InP|InNP)", context) else 0.0
        if any(
            k not in tokens(goal)
            for k in ("n", "m", "h", "hbad", "hm")
            if k in tokens(t.split(":=")[-1])
        ):
            return 0.01
        return 0.85 if t.startswith("have ") else 0.77
    if t.startswith("grind ["):
        return 0.86 if "fact" in context or "hbad" in context else 0.46
    if t.startswith("solve_by_elim ["):
        return 0.72 if shape(goal) not in ("∃", "and") else 0.16
    if t.startswith("simp_all only"):
        return 0.75 if t.split("[")[1][:-1] in tokens(goal) else 0.0
    if t == "assumption" and f": {g}\n" in context:
        return 1.0
    if t.startswith("apply ") and re.search(r"\b" + re.escape(t[6:]) + r" : ", context):
        return 0.84 if shape(goal) == "False" else 0.37
    return plausibility(move, goal)


class Controller:
    """S1–S6 plus an online Beta posterior over admissible proof-state changes."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.stats: dict[str, list[int]] = {}
        self.context = None
        self.pending = None
        self.training = []

    def perceive(self, goals: list[str]) -> None:
        status = 0 if self.pending is None else self.pending[1]
        observation = signal(goals, status)
        if self.pending is not None:
            family, _ = self.pending
            self.agent.observe(self.context, family, observation)
            if len(self.context.actions) == 48:
                self.training.append(self.agent.consolidate(self.context))
                self.context = None
            self.pending = None
        if self.context is None:
            self.context = self.agent.begin(observation)

    @staticmethod
    def keys(move: Move, goal: str) -> tuple[str, str]:
        return f"class:{shape(goal)}:{move.family}", f"move:{shape(goal)}:{move.text}"

    def select(self, node: Node, menu: list[Move]) -> tuple[int, dict]:
        self.perceive(node.goals)
        signal_gain, _ = self.agent.consider(self.context)
        indices = [i for i in range(len(menu)) if i not in node.attempted]
        goal = node.goals[0]
        priors, counts = [], []
        for i in indices:
            move = menu[i]
            priors.append(
                relevance(move, goal, node, i) if node.focused else plausibility(move, goal)
            )
            cat, specific = self.keys(move, goal)
            counts.append(
                np.array(self.stats.get(cat, [0, 0])) * 0.12
                + np.array(self.stats.get(specific, [0, 0]))
            )
        if node.focused:
            # Bound historical effective sample size when the task distribution shifts.
            counts = [c * min(1.0, 1.8 / max(c.sum(), 1.0)) for c in counts]
        prior = 0.04 + 0.86 * np.array(priors)
        a, b = np.array(counts).T
        a, b = a + 2.6 * prior, b + 2.6 * (1 - prior)
        success = a / (a + b)
        local = beta_gain(a, b)
        sensor = np.array([signal_gain[menu[i].family] for i in indices])
        # The task prior prefers Lean-admissible, novel states. There is no
        # supervised tactic dataset or target proof. The term is explicit.
        cost = efe(local + sensor, success, preferred=0.85)
        j = int(self.agent.rng.choice(np.flatnonzero(cost <= cost.min() + 1e-10)))
        return indices[j], {
            "G": float(cost[j]),
            "gain": float(sensor[j]),
            "beta_gain": float(local[j]),
            "predict": float(success[j]),
            "sources": [b.origin for b in self.agent.workspace.broadcast],
        }

    def update(self, move: Move, goal: str, novel: bool, solved: bool) -> None:
        for key in self.keys(move, goal):
            self.stats.setdefault(key, [0, 0])[0 if novel else 1] += 1
        self.pending = (move.family, 1 if solved else (0.5 if novel else -1))
