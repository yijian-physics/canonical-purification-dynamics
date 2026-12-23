"""Small independent checks of compressed bridge diagnostics."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix_to_mpo, tn
from ...compact_siip.adaptive import tt
from ...dynamical_markov import bridge as old
from ...dynamical_markov.reference import root, entropy
from ...local_lift_comparison import core
from ...cmi_loss_lift.s120 import reduced
from .geometry import active_action, optimum, sectors
from .join import chosen_loss
from .prepare import pair_error
from .wide import marginal


def random_half(rank):
    rng = np.random.default_rng(4481)
    a = np.zeros((8, rank), complex)
    a[[0, 3, 5, 6]] = rng.normal(size=(4, rank)) + 1j * rng.normal(size=(4, rank))
    return (a @ a.conj().T) / np.linalg.norm(a) ** 2


@pytest.mark.parametrize("k,m,rank", [(2, 1, 4), (2, 2, 2), (1, 1, 1), (1, 2, 3)])
def test_asymmetric_optimum_matches_dense_polar(k, m, rank):
    n = 3
    r = random_half(rank)
    x = root(r)
    a, b = old.unfold(x, n, k)[0], old.unfold(x, n, m)[1]
    l, u = old.flip(k)[0], old.flip(m)[1]
    incoming = np.kron(a, b)
    c, s = old.WEIGHTS
    target = c * incoming + s * np.kron(a[l], b[u])
    z, d, vh = np.linalg.svd(target @ incoming.conj().T)
    dmin = optimum(x, n, k, m)
    assert dmin == pytest.approx(np.linalg.norm((z @ vh) @ incoming - target), abs=2e-7)
    assert dmin == pytest.approx(np.sqrt(max(0.0, 2 - 2 * d.sum())), abs=2e-7)
    local = np.kron(reduced(r, n, range(n - k, n)), reduced(r, n, range(m)))
    gate = core.fit(local, old.channel(local, m), 0, k + m)
    err, out = active_action(x, n, k, gate, m)
    expected = gate.act(incoming[None])[0]
    residual = incoming - gate.basis @ (gate.basis.conj().T @ incoming)
    assert err == pytest.approx(np.linalg.norm(expected - target), abs=2e-7)
    assert out == pytest.approx(np.linalg.norm(residual), abs=2e-7)
    ci, co, loss = chosen_loss(r, n, k, m)
    before = np.kron(r, r)
    after = old.channel(before, n)
    assert ci - co == pytest.approx(
        entropy(after) - entropy(before) - entropy(old.channel(local, m)) + entropy(local),
        abs=1e-11,
    )
    assert dmin <= np.sqrt(max(0.0, -2 * np.expm1(-loss / 2))) + 2e-7


def test_sector_check_rejects_general_input():
    a = np.ones((16, 4), complex) / 8
    with pytest.raises(ValueError):
        sectors(a, 2, old.flip(2)[0])


def test_unit_bond_reduction_with_complex_inputs():
    rng = np.random.default_rng(335)
    halves = []
    for n in [3, 4]:
        a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
        halves += matrix_to_mpo(a / np.linalg.norm(a), n).tensors
    state = tt(halves)
    state.center = 0
    state.move_center(state.n - 1)
    dense = state.dense()
    for start, width in [(0, 3), (2, 2), (1, 5), (0, 7)]:
        expected = core.physical_marginal(state, start, width)
        np.testing.assert_allclose(marginal(state, start, width), expected, atol=1e-13)
    np.testing.assert_allclose(state.dense(), dense, atol=1e-13)


def test_pair_error_preserves_complex_phase():
    target = root(random_half(4))
    for c in [0.989, 1.0, 1j, -1.0, np.exp(1j * 0.3)]:
        y = c * target
        record = pair_error(y, target)
        assert record["pair_error"] == pytest.approx(
            np.linalg.norm(np.kron(y, y) - np.kron(target, target)), abs=2e-7
        )
        assert record["error"] == pytest.approx(abs(c - 1))
