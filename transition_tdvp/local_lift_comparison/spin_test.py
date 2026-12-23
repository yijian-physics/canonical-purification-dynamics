"""Independent physical channel checks for the S120 lift."""

import numpy as np
import pytest
from ..offcritical_siip.spin import local_channel
from .spin import terms, channel, scheduled_marginal, run, clocks


@pytest.mark.parametrize("gamma", (0.0, 1.0))
def test_channel_and_partial_trace_at_an_intermediate_sweep(gamma):
    n, h = 5, 0.023
    jumps = terms(n, gamma)
    rho = np.ones((2**n, 2**n)) / 2**n
    elapsed = np.zeros(len(jumps))
    for i, term in enumerate(jumps):
        rho = channel(h, term, n)(rho, 0)
        elapsed[i] = h
        # Trace both physical endpoints of an interior three-site window.
        local = np.einsum("lbrldr->bd", rho.reshape(2, 8, 2, 2, 8, 2))
        np.testing.assert_allclose(
            scheduled_marginal(1, 3, jumps, elapsed), local, atol=2e-14
        )
    np.testing.assert_allclose(rho, local_channel(n, h, gamma), atol=2e-14)


@pytest.mark.parametrize("marginals", ("incoming", "scheduled"))
def test_full_support_lift_retains_the_principal_branch(marginals):
    result = run(3, 1.0, 3, 3, 16, marginals, horizon=0.125)
    assert result["summary"]["peak"] < 1e-6


def test_independent_mesh_is_the_same_for_different_sizes_and_caps():
    a, source = clocks(10, 1.0, 8.0, 1, 0.5, mesh="fixed")
    b, other = clocks(8, 0.0, 8.0, 1, 0.5, mesh="fixed")
    assert a == b and source == other
    assert {0.0, 0.01, 0.125, 0.5, 2.0, 4.0, 8.0} <= set(a)
    assert 0 < min(np.diff(a)) <= max(np.diff(a)) <= 0.5


def test_gate_split_retries_a_finite_svd_without_changing_the_amplitude(monkeypatch):
    from copy import deepcopy
    from factor_tdvp.tangent_solver import matrix_to_mpo, matrix
    from .core import CompactGate, apply_compact

    rng = np.random.default_rng(713)
    initial = rng.normal(size=(16, 16))
    initial = initial + initial.T
    initial /= np.linalg.norm(initial)
    x = matrix_to_mpo(initial, 4, 16)
    expected = deepcopy(x)
    q, _ = np.linalg.qr(rng.normal(size=(16, 2)))
    rotation = np.array([[0.0, 1.0], [-1.0, 0.0]])
    gate = CompactGate(q, rotation, 0.0)
    apply_compact(expected, 1, 2, gate)

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("simulated divide-and-conquer nonconvergence")

    monkeypatch.setattr(np.linalg, "svd", fail)
    apply_compact(x, 1, 2, gate)
    np.testing.assert_allclose(matrix(x), matrix(expected), atol=3e-14)
