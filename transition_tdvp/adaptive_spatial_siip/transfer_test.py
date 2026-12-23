"""Dense controls for physical generators, signed exports, and candidate isolation."""

import numpy as np
import pytest
from scipy.linalg import expm

from ..coherent import _CREATE, _spin_at
from ..compact_siip.blocks import apply_mpo
from ..loss_siip.gaussian_study import gain, pair
from .transfer import CASES, _contract, initial, legacy, physical_generator
from .transfer_runs import candidate_only
from .transfer_scale import Case, export_pair, ring_scores


def random_operator(n):
    rng = np.random.default_rng(321)
    a = rng.normal(size=(2**n,) * 2) + 1j * rng.normal(size=(2**n,) * 2)
    return (a + a.conj().T) / (2**n)


@pytest.mark.parametrize("name,prep", CASES)
def test_input_conversion(name, prep):
    y, times, _, info = initial(name, prep)
    old, export, t = legacy.load(name, prep)
    assert times == list(t)
    assert np.linalg.norm(_contract(y) - export(old.initial())) < 1.0e-12
    assert info["conversion_error"] < 1.0e-12


@pytest.mark.parametrize("n", [4, 6])
@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_physical_jumps(n, gamma):
    x = random_operator(n)
    create = [_spin_at(n, i, _CREATE, True).toarray() for i in range(n)]
    no_string = [_spin_at(n, i, _CREATE, False).toarray() for i in range(n)]
    z = [_spin_at(n, i, np.diag([1.0, -1.0])).toarray() for i in range(n)]

    def rhs(operators, edge=False):
        jumps = [j + k for j, k in zip(operators, operators[1:])]
        jumps.extend([np.sqrt(gamma) * j for j in operators])
        if edge:
            jumps.extend([operators[0], operators[-1]])
        out = np.zeros_like(x)
        for j in jumps:
            m = j.conj().T @ j
            out += j @ x @ j.conj().T - 0.5 * (m @ x + x @ m)
        return out

    pump = apply_mpo(physical_generator("pump", n, gamma), x)
    assert np.linalg.norm(rhs(create) - pump) < 1.0e-11
    assert np.linalg.norm(rhs(no_string) - pump) > 0.1
    spin = apply_mpo(physical_generator("S120", n, gamma), x)
    assert np.linalg.norm(rhs(z, True) - spin) < 1.0e-11
    ring = apply_mpo(physical_generator("SWSSB", n), x)
    assert np.linalg.norm(legacy.events(n, 0.8)(x) - ring) < 1.0e-11


@pytest.mark.parametrize("t", [0.0, 0.25, 0.5])
def test_remote_pair_signs(t):
    q = expm(-0.5 * t * gain(6))
    q = q @ pair(6) @ q
    root, radius = export_pair(q, 64)
    w, v = np.linalg.eigh(q)
    direct = legacy.export_angle((v * np.arccos(np.sqrt(w))) @ v.T)
    assert np.linalg.norm(_contract(root.tensors) - direct) < radius + 1.0e-12


def test_ring_observer_keeps_off_diagonal_mass():
    n = 6
    y, _, _, _ = initial("SWSSB", "pair")
    y[0][0, 1, 0] += 0.13j
    case = Case("SWSSB", n, "pair", 0.0, 1.0)
    (row,) = list(ring_scores([(0.0, y)], case))
    assert row["leakage"] > 1.0e-3
    ref = legacy.reference("SWSSB", "pair", [0.0])[0]
    assert abs(row["error"] - np.linalg.norm(_contract(y) - ref)) < 1.0e-12


def test_runtime_barrier():
    from ..compact_siip.blocks import FullCore

    with candidate_only():
        for f in (legacy.reference, legacy.export_angle, legacy.evolve, FullCore.force):
            with pytest.raises(AssertionError, match="offline control"):
                f()


@pytest.mark.parametrize("n", [4, 5])
def test_independent_projected_actions(n):
    """Even and odd pivots, with both seam terms and physical JW rails."""
    from ..compact_siip.real_action import RealAction
    from ..compact_siip.source import FactorizedSource
    from ..compact_siip.tiles import Rails, Tiled
    from ..loss_siip import spin
    from ..pump_scaling.kernels import make_space

    a = random_operator(n)
    y = spin.supplied(a / np.linalg.norm(a), n, 3)
    z = make_space(y)
    tiled = Tiled(z, y)
    v = np.random.default_rng(77).normal(size=z.dimension)
    assert np.linalg.norm(tiled(v) - RealAction(z, y)(v)) < 1.0e-11
    for name in ("SWSSB", "S120", "pump"):
        g = physical_generator(name, n)
        submitted = tiled.source(Rails(g))
        reference = FactorizedSource(g)(y, z)
        assert np.linalg.norm(submitted - reference) < 1.0e-11


def test_backend_witnesses():
    from ..compact_siip import adaptive
    from ..loss_siip import spin
    from ..pump_scaling.kernels import make_space

    a = random_operator(4)
    y = spin.supplied(a / np.linalg.norm(a), 4, 3)
    z = make_space(y)
    with candidate_only() as counts:
        adaptive.Tiled(z, y)
        adaptive.RealAction(z, y)
    assert counts == {"tile_calls": 1, "sweep_calls": 1}


@pytest.mark.parametrize("gamma", [0.0, 1.0])
@pytest.mark.parametrize("cap", [8, 32, 64])
def test_signed_pump_radius(gamma, cap):
    """Check both the thermal and the long-range pair score at small size."""
    from ..pump_scaling.representation import independent_root

    n, t = 6, 1.25
    kernel = expm(-0.5 * t * (gain(n) + gamma * np.eye(n)))
    for supplied in (np.eye(n), pair(n)):
        q = kernel @ supplied @ kernel
        if np.array_equal(supplied, np.eye(n)):
            target, info = independent_root(n, t, gamma, cap)
            radius = info["signed_export_upper"]
        else:
            target, radius = export_pair(q, cap)
        p, u = np.linalg.eigh(q)
        angle = (u * np.arccos(np.sqrt(np.clip(p, 0, 1)))) @ u.T
        assert (
            np.linalg.norm(_contract(target.tensors) - legacy.export_angle(angle)) <= radius + 2e-6
        )
