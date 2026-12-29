"""Train solely on simulated interaction. One line per episode, with the executed actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .agent import Agent, Settings
from .checkpoint import load, save
from .world import ACTIONS, Playground


def setup() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def play(agent: Agent, *, drag: float = 0.20, mass: float = 0.24) -> dict:
    seed = agent.config.seed + 1000003 * agent.episodes
    env = Playground(seed, drag=drag, mass=mass)
    c = agent.begin(env.reset())
    contacts, commands = [], []
    for t in range(48):
        act = agent.choose(c)
        commands.append(act)
        obs, executed, contact = env.step(act)
        if contact:
            contacts.append(t)
        motor = int(np.flatnonzero((ACTIONS == executed).all(1))[0])
        agent.observe(c, motor, obs)
    return {
        **agent.consolidate(c),
        "sim_seed": seed,
        "drag": drag,
        "mass": mass,
        "commands": commands,
        "applied": c.actions,
        "contacts": contacts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=128, help="additional episodes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--no-analogy", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=Path("local/playground"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    setup()
    if args.resume:
        agent = load(args.resume)
    else:
        agent = Agent(
            Settings(seed=args.seed, replay=not args.no_replay, analogy=not args.no_analogy)
        )
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "episodes.jsonl").open("x") as log:
        for i in range(args.episodes):
            row = play(agent)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=log, flush=True)
            if (i + 1) % 32 == 0 or i + 1 == args.episodes:
                save(agent, args.out / "agent.safetensors")
                print(
                    f"episode {agent.episodes} | steps {agent.steps} | MSE {row['prediction_mse']:.4f} "
                    f"| latent std {row['latent_std']:.4f} | memory {row['memory_size']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
