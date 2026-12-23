"""Checks independent of the stored outcome counts."""

from copy import deepcopy
import pytest
import numpy as np
from . import interior as sim, dimer, eleven, audit
from .interior import ref, matrix, tt, flip, Q, geometry


@pytest.mark.parametrize("n,p", [(7, 0.5), (9, 0.15)])
def test_local_dimer_edge_observer(n, p):
    t = 0.5
    j = n // 2 - 1
    a = ref.bath_layer(ref.physical(n, 0, t), p)
    b = (1 - Q) * a + Q * flip(a, j, 2)
    x, z = map(ref.root, (a, b))
    m, U = dimer.inputs(t, p, j)
    m2 = (1 - Q) * m + Q * U @ m @ U
    X, Z = map(ref.root, (m, m2))
    raw = dimer.embed(n, j, X, X)
    target = dimer.embed(n, j, X, Z)
    for y, v in [(raw, x), (target, z)]:
        assert np.linalg.norm(matrix(tt(y)) - v) < 1e-9
    for w in (4, 6):
        l = j + 1 - w // 2
        g = dimer.geom(
            raw, target, ((j, dimer.offset(m, j)), ref.entropy(m2) - ref.entropy(m)), l, w
        )
        r = geometry(a, b, x, z, n, j, l, w)
        for key in ["ci", "co", "d", "L"]:
            assert abs(g[key] - r[key]) < 1e-8
    assert dimer.metric(raw)["ranks"] == sim.stats(x, n)["ranks"]


@pytest.mark.parametrize("v,t,p", [(0.5, 0.2, 0), (4.0, 0.5, 0.5), (64.0, 0.2, 0)])
def test_generalized_reference(v, t, p):
    n, m, j = 7, 3, 2
    x, inf = eleven.density(m, v, t)
    a = eleven.expand(eleven.basis.bath(x, np.full(m, float(p))))
    direct = ref.bath_layer(ref.physical(n, v, t), p)
    assert np.linalg.norm(eleven.embed(a) - direct) < 1e-11 and inf["tail"] < 2e-16
    i = np.arange(len(a)) ^ (1 << (n - j - 2))
    x, e = eleven.spectral(a)[:2]
    z, f = eleven.spectral((1 - Q) * a + Q * a[np.ix_(i, i)])[:2]
    b = (1 - Q) * direct + Q * flip(direct, j, 2)
    assert np.linalg.norm(eleven.embed(z) - ref.root(b)) < 2e-7
    X, Z = eleven.embed(x), eleven.embed(z)
    offset = ref.entropy(sim.reduced(direct, n, [0, 1, 4, 5, 6])) - e
    for w, l in ((4, 1), (6, 0)):
        d = eleven.observe(X, Z, direct, n, j, w, offset, f - e)
        g = sim.geometry(direct, b, X, Z, n, j, l, w)
        for k in ("ci", "co", "d", "L"):
            assert abs(d[k] - g[k]) < 1e-7
    assert eleven.stats(Z - X, n)["ranks"] == sim.stats(Z - X, n)["ranks"]


def test_residual_and_identity():
    x = sim.trial(5, 2.0, 0.5, 0.15, "main", sim.verify())
    assert x["velocity"]["omitted"] < 1e-10
    audit.inspect(x, sim.verify())
    with pytest.raises(AssertionError):
        audit.inspect(x, "bad")
    with pytest.raises(AssertionError):
        y = deepcopy(x)
        y["gates"]["adaptive"]["queries"][0]["r"] = 5
        audit.inspect(y, sim.verify())
    with pytest.raises(AssertionError):
        y = deepcopy(x)
        y["ranked"]["trace"][-1][1] += 1
        audit.inspect(y, sim.verify())


def test_thresholds_and_sign():
    assert audit.grade(dict(complete=True, peak=0.01 - 2e-6), 2e-6) == "uncertain"
    assert audit.grade(dict(complete=False, peak=0.0001), 2e-6) == "time"
    assert (
        audit.grade(dict(complete=False, status="source workspace limit", peak=0), 2e-6) == "memory"
    )
    x = sim.matrix_to_mpo(ref.root(ref.rho(5, 2.0, 0.5)), 5)
    assert np.isclose(dimer.chain_distance(x.tensors, sim.tn.scale(x, -1).tensors), 2.0)
    assert audit.group(0.1) == "boundary"


def test_reproduce_calibration():
    from ..adaptive_local_lift.bridges.geometry import optimum, measure

    x = ref.root(ref.rho(5, 0.5, 0.001, True))
    assert abs(optimum(x, 5, 3) - 0.00006062624) < 1e-9
    assert abs(measure(5, 0.001, 3, 1, x)["error"] - 0.000640847) < 1e-8
