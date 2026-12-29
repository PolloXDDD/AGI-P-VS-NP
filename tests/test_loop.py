import numpy as np
import torch

from noema.agent import Agent, Settings
from noema.checkpoint import load, save
from noema.train import play, setup


def test_checkpoint_resumes_exactly(tmp_path):
    setup()
    agent = Agent(Settings(seed=10, updates=1))
    assert play(agent)["wrote_memory"]
    path = tmp_path / "test.safetensors"
    save(agent, path)
    resumed = load(path)
    expected, actual = play(agent), play(resumed)
    assert actual == expected
    assert actual["experiments"]
    np.testing.assert_array_equal(agent.dynamics.cov, resumed.dynamics.cov)
    for p, q in zip(agent.model.parameters(), resumed.model.parameters()):
        assert torch.equal(p, q)
    # A projection can be outbid in episode 2. By episode 3 S5 wins a slot.
    assert play(resumed)["bids"]["S5"] > 0


def test_ablations_disable_real_paths():
    setup()
    agent = Agent(Settings(replay=False, analogy=False, updates=1))
    play(agent)
    report = play(agent)
    assert report["bids"] == {"S2": 48}
    assert not agent.memory.items and not agent.schemas and not report["experiments"]
