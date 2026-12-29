"""Summarize an episode ledger without refitting a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def summarize(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    counts = Counter()
    wins = base = total = 0
    for row in rows:
        for trial in row["experiments"]:
            wins += trial["kind"] == trial["observed"]
            if counts:
                base += counts.most_common(1)[0][0] == trial["observed"]
            counts[trial["observed"]] += 1
            total += 1
    return {
        "episodes": len(rows),
        "steps": sum(len(r["applied"]) for r in rows),
        "contacts": sum(len(r["contacts"]) for r in rows),
        "relations": rows[-1]["types"],
        "event_fraction": mean(r["event_fraction"] for r in rows),
        "memory_size": rows[-1]["memory_size"],
        "projections_tested": total,
        "exact_matches": wins,
        "online_mode_matches": base,
        "last_32_mean_latent_std": mean(r["latent_std"] for r in rows[-32:]),
        "last_32_mean_prediction_mse": mean(r["prediction_mse"] for r in rows[-32:]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    print(json.dumps(summarize(parser.parse_args().ledger), indent=2))
