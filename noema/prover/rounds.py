"""Further proof experiments. Each round resumes the preceding learner."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

from ..checkpoint import load
from ..train import setup
from .search import run
from .tasks import Problem, suite


def bridges():
    base = [replace(p, focused=True, budget=600) for p in suite()[6:8]]
    module = "Complexity.OracleChain"
    return base + [
        Problem(
            "mismatchExcludes",
            "(O : Oracle) (m : Machine) (n : Nat) (hbad : Mismatch m O n)",
            "¬ Decides O m (slice O)",
            module=module,
            focused=True,
            budget=330,
            facts=("Decides.accepts h (unary n)", "Decides.accepts h1 (unary n)"),
            definitions=("Mismatch", "Decides"),
            rules=("Mismatch", "Decides.accepts"),
        ),
        Problem(
            "sliceDefeats",
            "(m : Machine)",
            "¬ Decides separatingOracle m (slice separatingOracle)",
            module=module,
            focused=True,
            budget=700,
            definitions=("Mismatch", "Decides"),
            facts=(
                "arbitrarily_late m 0",
                "Decides.accepts h (unary n)",
                "Decides.accepts h1 (unary n)",
            ),
            rules=("Mismatch", "Decides.accepts"),
        ),
        Problem(
            "emptySlice",
            "(x : Word)",
            "¬ slice emptyOracle x",
            module=module,
            focused=True,
            definitions=("slice", "emptyOracle"),
            rules=("slice", "emptyOracle"),
            budget=160,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=["bridges"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path("runs/search-01"))
    args = parser.parse_args()
    setup()
    subprocess.run(["lake", "build"], check=True)
    agent = load(args.prior / "agent.safetensors")
    stats = json.loads((args.prior / "policy.json").read_text())
    run(bridges(), agent, args.out, namespace="Bridges", stats=stats)


if __name__ == "__main__":
    main()
