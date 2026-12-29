import numpy as np
import pytest
import torch

from noema.analogy import Edge, Operators, Schema, align, project, transport


def test_operator_discovery_retains_types_without_fillers():
    ops = Operators()
    assert ops.identify(np.array([1.0, 0.0])) == ops.identify(np.array([0.8, 0.02]))
    assert ops.identify(np.array([-1.0, 0.0]), learn=False) == -1
    assert ops.identify(np.array([-1.0, 0.0])) == 1
    assert ops.counts == [2, 1]


def test_transport_marginals_and_surface_penalty():
    torch.manual_seed(3)
    matrix = transport(torch.randn(4, 5))
    torch.testing.assert_close(matrix.sum(0), torch.full((5,), 0.8))
    torch.testing.assert_close(matrix.sum(1), torch.ones(4))
    identical = Schema(torch.eye(2), ())
    p, _ = align(identical, identical, beta=1)
    assert p[0, 1] > 0.99
    with pytest.raises(ValueError):
        align(identical, Schema(torch.eye(2), (), (1, 0)))


def test_permuted_partial_graph_transfers_hidden_relation_and_has_gradients():
    torch.manual_seed(4)
    a = torch.randn(4, 5, requires_grad=True)
    b = torch.randn(4, 5, requires_grad=True)
    source = Schema(a, (Edge(0, 1, 1), Edge(1, 2, 2), Edge(2, 3, 3), Edge(0, 4, 3)))
    target = Schema(b, (Edge(2, 1, 0), Edge(0, 2, 3), Edge(3, 3, 1)))
    p, score = align(source, target)
    assert p.argmax(1).tolist() == [2, 0, 3, 1]
    assert [g.edge for g in project(source, target, p)] == [Edge(2, 4, 1)]
    score.backward()
    for anchor in (a, b):
        assert torch.isfinite(anchor.grad).all() and anchor.grad.norm() > 0
