"""An isolated Lean process for a single goal. The wire protocol is two integers."""

from __future__ import annotations

import json
import os
import select
import subprocess
import tempfile
import time
from pathlib import Path

from .tasks import Problem, Move


class Session:
    def __init__(self, problem: Problem, moves: list[Move], timeout: float = 20):
        self.problem, self.moves, self.timeout = problem, moves, timeout
        self.proc = None
        self.root = None
        self.temp = None
        self.solved = False
        self.diagnostics = []

    def __enter__(self):
        if not Path(".lake/build/lib/lean/Probe.olean").exists():
            raise RuntimeError("run lake build first")
        Path("local").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir="local", prefix="lean-")
        source = Path(self.temp.name) / "Search.lean"
        menu = ",\n    ".join(f"({move.text})" for move in self.moves)
        source.write_text(
            f"import {self.problem.module}\nimport Probe\nopen Complexity\n"
            "set_option Elab.async false\nset_option maxHeartbeats 12000000\n"
            f"example {self.problem.signature} := by\n  noema_probe {len(self.moves)} [\n    {menu}]\n"
        )
        try:
            self.proc = subprocess.Popen(
                ["lean", "-M2048", "-j1", str(source)],
                env={**os.environ, "LEAN_PATH": str(Path(".lake/build/lib/lean").resolve())},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                text=False,
            )
            self.root = self._receive()
            return self
        except BaseException:
            self.close()
            raise

    def _receive(self) -> dict:
        end = time.monotonic() + self.timeout
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0 or not select.select([self.proc.stdout], [], [], remaining)[0]:
                raise TimeoutError(f"Lean exceeded {self.timeout}s on {self.problem.name}")
            line = self.proc.stdout.readline().decode()
            if not line:
                raise RuntimeError("Lean exited before answering\n" + "".join(self.diagnostics))
            if line.startswith("NOEMA "):
                return json.loads(line[6:])
            self.diagnostics.append(line)

    def step(self, state: int, index: int) -> dict:
        if self.solved or state < 0 or not 0 <= index < len(self.moves):
            raise ValueError("invalid session move")
        self.proc.stdin.write(f"{state:d} {index:d}\n".encode())
        result = self._receive()
        if result.get("goals") == []:
            self.solved = True
            tail, _ = self.proc.communicate(timeout=self.timeout)
            if self.proc.returncode:
                raise RuntimeError(f"Lean rejected final state: {tail.decode()}")
        return result

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.communicate(b"stop\n", timeout=3)
            except (subprocess.TimeoutExpired, BrokenPipeError):
                self.proc.kill()
                self.proc.communicate()
        if self.temp is not None:
            self.temp.cleanup()

    def __exit__(self, *exc):
        self.close()
