import numpy as np
import pytest
import torch

from noema.inference import Bid, Dynamics, Workspace, beta_gain, efe, test_gain as information
from noema.memory import Episode, Memory
from noema.prediction import JEPA, WIDTH, spread
from noema.sensors import DeltaSpikes, limit_reflex
from noema.world import Playground, field


def test_physics_repeats_and_observations_do_not_label_passive_objects():
    a, b = Playground(7), Playground(7)
    np.testing.assert_array_equal(a.reset(), b.reset())
    for i in range(64):
        np.testing.assert_array_equal(a.step(i % 9)[0], b.step(i % 9)[0])
    xy, v = a.data.qpos.reshape(-1, 2), a.data.qvel.reshape(-1, 2)
    perm = [0, 2, 1]
    np.testing.assert_allclose(field(xy, v, 0), field(xy[perm], v[perm], 0), atol=1e-6)
    assert a.data.time == pytest.approx(6.4)
    np.testing.assert_array_equal(
        limit_reflex(np.array([0.9, -0.9]), np.ones(2), np.ones(2)), [-1, 1]
    )


def test_spikes_bound_reconstruction_error_and_quiet_down():
    core = DeltaSpikes()
    sample = np.random.default_rng(0).normal(size=(50, 8))
    for _ in range(24):
        estimate, events = core.read(sample)
        assert abs(estimate - sample).max() < core.threshold + 1e-6
    assert np.count_nonzero(events) == 0
    with pytest.raises(ValueError):
        core.read(np.full_like(sample, np.nan))


def test_causal_encoder_and_gradient_boundary():
    torch.manual_seed(5)
    model = JEPA()
    x = torch.randn(2, 36, 8, 8)
    y = x.clone()
    y[:, 25:] *= -1
    zs, _ = model.online(x)
    other, _ = model.online(y)
    for a, b in zip(zs, other):
        torch.testing.assert_close(a[:, :25], b[:, :25])
    _, assignment = model.online.slots(x[:, 0])
    torch.testing.assert_close(assignment.sum(-1), torch.ones(2, 8))
    loss = model.loss(x, torch.randn(2, 35, 9))
    assert loss.errors.shape == (2, 3)
    loss.objective.backward()
    assert all(p.grad is None for p in model.target.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.online.parameters()
    )
    assert spread(torch.zeros(3, 32, WIDTH)) > spread(torch.randn(3, 32, WIDTH))
    with torch.no_grad():
        p, q = next(model.online.parameters()), next(model.target.parameters())
        old = q.clone()
        p.add_(1)
        model.update_target(0.25)
        torch.testing.assert_close(q, old + 0.25)


def test_information_is_about_diagnostic_experiments():
    # Even maximal uncertainty gives zero information with indistinguishable outcomes.
    assert information(0.5, np.array([0.4]), np.array([0.4]))[0] == pytest.approx(0)
    assert information(0.5, np.array([1.0]), np.array([0.0]))[0] == pytest.approx(np.log(2))
    assert beta_gain(1.0, 1.0) > beta_gain(10.0, 10.0) > 0
    uniform = efe(np.array([0.1, 0.2]), np.array([0.05, 0.95]))
    assert uniform[0] - uniform[1] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        efe(np.zeros(1), np.zeros(1), preferred=1)


def test_bayesian_update_local_to_action():
    d = Dynamics(3, 4)
    z = np.ones(4)
    _, before = d.predict(z)
    d.observe(z, 1, z * 2)
    pred, after = d.predict(z)
    assert after[0] == before[0] and after[1] < before[1]
    assert (pred[1] > 0).all() and (pred[0] == 0).all()


def test_workspace_capacity_and_memory_surprise():
    workspace = Workspace(1)
    gain = workspace.deliberate([Bid("s3", np.array([1]), 1), Bid("s2", np.array([2]), 0.5)])
    assert gain[0] == 2 and workspace.broadcast[0].origin == "s2"
    mem = Memory(2)

    def item(s):
        return Episode(torch.zeros(2), torch.ones(2), np.array([s]), s, s)

    assert mem.write(item(1))
    assert not mem.write(item(0.5))
    assert mem.write(item(100))
    assert mem.recall(np.array([0.8]))[0].surprise == 1
    draws = mem.sample(np.random.default_rng(1), 100)
    assert sum(e.residual == 100 for e in draws) > 75
