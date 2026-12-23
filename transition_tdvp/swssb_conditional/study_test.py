"""Physical preparations, strong-sector derivatives and benchmark diagnostics."""

import numpy as np
import pytest
from .baseline import pair_train, PairAdapter
from ..compact_siip.ring_action import ChargeAction
from ..root_only_certified.ring_solver import Frame
from ..root_only_certified.ring_observer import vector
from ..scalable_siip.ring_channel import relative_root
from .lift import event, apply_rotations, rotations
from .study import initial_population, physical_sweep, exact_populations
from .locality import references, cmi
from .adaptive import preview, choose
from .halo import halo_rotations
from .schedule import centers


@pytest.mark.parametrize("prep", ["uniform", "pairs"])
def test_finite_exact_references(prep):
    t = [0, 0.01, 0.125, 0.5]
    a = list(exact_populations(6, 0.3, prep, t))
    b = list(references(6, 0.3, prep, t))
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=4e-15)
    np.testing.assert_allclose(
        physical_sweep(a[0], 6, 0.3, 0.0001),
        next(exact_populations(6, 0.3, prep, [0.0001])),
        atol=2e-13,
    )
    for order in ("spatial", "cycling", "layers"):
        assert sorted(centers(7, 3, order)) == list(range(7))


def test_even_sylvester_action_and_pair_opening():
    n = 6
    p = initial_population(n, "pairs")
    x, rec = PairAdapter(n, 0.3).open(0.01, 8, 16)
    np.testing.assert_allclose(
        vector(pair_train(np.sqrt(p), n, 2)), np.sqrt(p), atol=4e-15
    )
    assert np.min(vector(x)) >= -1e-14
    assert rec["compression"] < 1e-13
    f = Frame(x)
    v = np.random.default_rng(314).normal(size=f.dimension)
    calc = ChargeAction(f, relative_root(x))(v)
    np.testing.assert_allclose(
        calc, 2 * f.encode(f.decode(v), relative_root(x).a), atol=2e-13
    )


def test_halo_obeys_exact_transport_and_orientation():
    p = np.random.default_rng(53).uniform(size=128)
    p /= p.sum()
    k = event(0.15, 0.125)
    blocks = halo_rotations(p, k, 1, 1, 1, 1)
    marginal = p.reshape(2, 2, 8, 2, 2).sum(axis=(0, 4))
    target = np.einsum("xy,lyr->lxr", k, marginal)
    np.testing.assert_allclose(
        blocks.swapaxes(1, 2) @ blocks,
        np.broadcast_to(np.eye(8), blocks.shape),
        atol=4e-14,
    )
    np.testing.assert_allclose(np.linalg.det(blocks), 1.0, atol=4e-14)
    np.testing.assert_allclose(
        apply_rotations(np.sqrt(marginal).reshape(1, 32, 1), blocks, 1, 1).ravel(),
        np.sqrt(target).ravel(),
        atol=4e-14,
    )


def test_collar_loss_and_empty_branches():
    n, r = 7, 1
    p = np.random.default_rng(1091).uniform(size=128)
    p[::3] = 0
    p /= p.sum()
    k = event(0.44, 0.125)
    joint = p.reshape(2, 2, 8, 2, 2).transpose(2, 1, 3, 0, 4).reshape(8, 4, 4)
    after = (k @ joint.reshape(8, -1)).reshape(joint.shape)
    loss = cmi(joint)[1] - cmi(after)[1]
    assert preview(p, k, r, 1, 1, "loss", 0.125) ** 2 == pytest.approx(
        0.125 * loss, abs=2e-15
    )
    assert choose(n, 1, 0, 0.44, 0, 0, "loss", lambda *_: 0) == 0


def test_one_step_canonical_transport_when_exterior_last_bit_is_fixed():
    rng = np.random.default_rng(193)
    p = rng.uniform(size=256) * (initial_population(8, "uniform") > 0)
    p /= p.sum()
    k = event(0.05, 0.25)
    m = p.reshape(4, 8, 4, 2)
    x = np.sqrt(p).reshape(1, 128, 2)
    gate = rotations(m.sum(axis=3), k, 2, 2)
    y = np.sqrt(np.einsum("su,lure->lsre", k, m))
    np.testing.assert_allclose(
        apply_rotations(x, gate, 2, 2).ravel(), y.ravel(), atol=4e-15
    )


@pytest.mark.parametrize("alpha", [0, 0.05, 0.44, 1])
def test_numpy_clock_matches_matrix_exponential_at_small_and_long_times(alpha):
    from .lift import uniformized_event

    for dt in [0, 1e-7, 0.01, 0.25, 1.0, 8.0, 32.0]:
        op = uniformized_event(alpha, dt)
        np.testing.assert_allclose(op, event(alpha, dt), atol=2e-14, rtol=2e-14)
        assert np.min(op) >= 0.0
        np.testing.assert_allclose(op.sum(axis=0), 1.0, atol=1e-14)


def test_stationary_pair_law_at_scrambling_endpoint():
    from .relaxation import stationary
    from ..swssb import swssb_generator

    for a in (0.05, 0.44, 0.8, 1.0):
        p = stationary(6, a, "pairs")
        assert np.sum(p) == pytest.approx(1.0)
        assert p[0] == pytest.approx(0.125 if a == 1 else 1.0)
        np.testing.assert_allclose(swssb_generator(6, a) @ p, 0.0, atol=2e-14)


def test_production_entry_is_root_only_and_agrees_with_exact_channel_composition():
    from .__main__ import evolve

    times = []
    for t, x in evolve(6, 0.15, "pairs", 1, 1, 8, 0.05, 0.125):
        times.append(t)
    p = initial_population(6, "pairs")
    for h in np.diff(times):
        p = physical_sweep(p, 6, 0.15, h)
    np.testing.assert_allclose(x.dense(), np.sqrt(np.maximum(p, 0)), atol=8e-14)
