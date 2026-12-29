import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from noema.prover.control import signal
from noema.prover.search import audit
from noema.prover.session import Session
from noema.prover.tasks import Problem

needs_lean = pytest.mark.skipif(not shutil.which("lake"), reason="Lean toolchain unavailable")


def test_lean_observation_is_state_and_feedback_sensitive():
    a = signal(["⊢ InP L"], 0)
    b = signal(["⊢ InNP L"], 0)
    assert a.shape == (49, 8)
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, signal(["⊢ InP L"], -1))


@needs_lean
def test_rejected_step_does_not_mutate_parent():
    subprocess.run(["lake", "build"], check=True)
    p = Problem("identity", "(Q : Prop)", "Q → Q")
    menu = p.menu()
    ids = {m.text: i for i, m in enumerate(menu)}
    with Session(p, menu) as session:
        assert "error" in session.step(0, ids["assumption"])
        result = session.step(0, ids["intro h"])
        assert not session.solved
        assert "error" in session.step(0, ids["assumption"])
        assert session.step(result["state"], ids["assumption"])["goals"] == []
        assert session.solved


@needs_lean
def test_published_ledger_paths_and_kernel():
    root = Path("runs/search-01")
    summary = json.loads((root / "summary.json").read_text())
    count = 0
    for item in summary:
        first, *attempts = map(
            json.loads, (root / f"{item['name']}.jsonl").read_text().splitlines()
        )
        assert len(attempts) == item["attempts"]
        paths = {0: []}
        closed = None
        for attempt in attempts:
            if "state" in attempt:
                text = first["menu"][attempt["move"]]["text"]
                path = paths[attempt["parent"]] + [text]
                paths[attempt["state"]] = path
                if attempt["goals"] == []:
                    closed = path
        assert closed == item["steps"]
        count += item["result"] == "checked"
    assert audit(root / "Proofs.lean", count) == (root / "kernel.txt").read_text()
