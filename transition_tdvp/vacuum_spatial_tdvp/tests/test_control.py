import numpy as np
import pytest
from ..control import Chart, FiniteDynamics, PAULI, interleave, transform
from ..spin_symmetry import isometries, restrict, expand
from ..observers import score


def test_capped_two_site_projector_against_explicit_variations():
    rng = np.random.default_rng(771)
    a = rng.normal(size=(16, 16))
    x = Chart.retract(a + a.T, 4, 2)
    g = rng.normal(size=(16, 16))
    g = (g + g.T) / 2
    wanted = transform(interleave(g, 4), PAULI.conj(), 4).real
    columns = []
    for site in range(3):
        a, b = x.cores[site : site + 2]
        dims = (a.shape[0], 4, 4, b.shape[-1])
        for j in range(np.prod(dims)):
            two = np.zeros(dims)
            two.flat[j] = 1
            chain = (
                x.cores[:site]
                + [two.reshape(dims[0], 16, dims[-1])]
                + x.cores[site + 2 :]
            )
            v = chain[0][0]
            for c in chain[1:]:
                v = (v @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[-1])
            columns.append(v.ravel())
    u, s, _ = np.linalg.svd(np.array(columns).T, full_matrices=False)
    u = u[:, s > s[0] * 1e-12]
    result, lost = x.project(g)
    actual = transform(interleave(result, 4), PAULI.conj(), 4)
    np.testing.assert_allclose(actual, u @ (u.T @ wanted), atol=2e-12)
    assert abs(np.linalg.norm(actual - wanted) - lost) < 1e-12
    assert np.linalg.norm(actual - wanted) > 1.0
    np.testing.assert_allclose(x.matrix(), x.matrix().conj().T, atol=1e-12)


@pytest.mark.parametrize("name", ("s120", "pump"))
def test_separate_vacuum_opening_and_small_projected_step(name):
    dyn = FiniteDynamics(name, 4, 16, 1e-8, "guarded")
    h = 1 / 1024
    seed = dyn.opening(h)
    assert (
        score(name, 0.0, dyn.vacuum().mpo(), basis=dyn.basis)["signed_actual"] < 1e-13
    )
    assert score(name, h, seed.mpo(), basis=dyn.basis)["signed_actual"] < 2e-7
    first, _ = dyn.step(seed, h, h / 8)
    assert score(name, h + h / 8, first.mpo(), basis=dyn.basis)["signed_actual"] < 1e-6


def test_symmetry_chart_matches_direct_full_spin_force():
    fast = FiniteDynamics("s120", 4, 16, 1e-8, "symmetric")
    full = FiniteDynamics("s120", 4, 16, 1e-8, "guarded")
    x = full.opening(0.002)
    np.testing.assert_allclose(fast.force(x)[0], full.force(x)[0], rtol=1e-6, atol=3e-8)
    a = x.matrix()
    b = sum(expand(restrict(a, u), u) for u in isometries(4))
    np.testing.assert_allclose(a, b, atol=3e-13)
