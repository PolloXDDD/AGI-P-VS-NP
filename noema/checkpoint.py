"""Portable, non-pickle snapshots at episode boundaries."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .agent import Agent, Settings
from .analogy import Edge, Schema
from .memory import Episode

FORMAT = "noema-1"


def save(agent: Agent, path: Path) -> None:
    """Save inference weights, optimizer, posterior, graphs, memory and RNG state."""
    tensors = {f"model.{k}": v for k, v in agent.model.state_dict().items()}
    optimizer = agent.optimizer.state_dict()
    for i, state in optimizer["state"].items():
        for k, value in state.items():
            tensors[f"adam.{i}.{k}"] = value
    for k in ("cov", "mean"):
        tensors[f"dynamics.{k}"] = torch.from_numpy(getattr(agent.dynamics, k))
    if agent.operators.prototypes:
        tensors["prototypes"] = torch.stack(
            [torch.from_numpy(p) for p in agent.operators.prototypes]
        )

    metadata = {
        "version": FORMAT,
        "config": asdict(agent.config),
        "episodes": agent.episodes,
        "steps": agent.steps,
        "rng": agent.rng.bit_generator.state,
        "groups": optimizer["param_groups"],
        "counts": agent.operators.counts,
        "threshold": agent.operators.threshold,
        "baseline": agent.memory.baseline,
        "items": [],
        "schemas": [],
    }
    for i, e in enumerate(agent.memory.items):
        metadata["items"].append([e.surprise, e.residual])
        tensors[f"memory.{i}.frames"] = e.frames
        tensors[f"memory.{i}.actions"] = e.actions
        tensors[f"memory.{i}.key"] = torch.from_numpy(e.key)
        tensors[f"memory.{i}.outcomes"] = torch.from_numpy(e.outcomes)
    for i, s in enumerate(agent.schemas):
        metadata["schemas"].append([[asdict(e) for e in s.edges], s.roles])
        tensors[f"graph.{i}"] = s.anchors

    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".safetensors.tmp")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in tensors.items()},
        tmp,
        metadata={"noema": json.dumps(metadata, allow_nan=False, separators=(",", ":"))},
    )
    tmp.replace(path)


def load(path: Path) -> Agent:
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = json.loads(file.metadata()["noema"])
        if meta["version"] != FORMAT:
            raise ValueError("incompatible snapshot version")
        agent = Agent(Settings(**meta["config"]))
        data = {k: file.get_tensor(k) for k in file.keys()}
    agent.episodes = meta["episodes"]
    agent.steps = meta["steps"]
    agent.rng.bit_generator.state = meta["rng"]
    agent.model.load_state_dict({k[6:]: v for k, v in data.items() if k.startswith("model.")})
    state = {}
    for k, v in data.items():
        if k.startswith("adam."):
            _, i, name = k.split(".")
            state.setdefault(int(i), {})[name] = v
    agent.optimizer.load_state_dict({"param_groups": meta["groups"], "state": state})
    for k in ("cov", "mean"):
        setattr(agent.dynamics, k, data[f"dynamics.{k}"].numpy().copy())
    agent.operators.threshold = meta["threshold"]
    agent.operators.counts = meta["counts"]
    if "prototypes" in data:
        agent.operators.prototypes = [p.numpy().copy() for p in data["prototypes"]]
    agent.memory.baseline = meta["baseline"]
    for i, (surprise, residual) in enumerate(meta["items"]):
        key = f"memory.{i}"
        agent.memory.items.append(
            Episode(
                data[key + ".frames"],
                data[key + ".actions"],
                data[key + ".key"].numpy(),
                surprise,
                residual,
                data[key + ".outcomes"].numpy(),
            )
        )
    for i, (edges, roles) in enumerate(meta["schemas"]):
        agent.schemas.append(
            Schema(data[f"graph.{i}"], tuple(Edge(**e) for e in edges), tuple(roles))
        )
    return agent
