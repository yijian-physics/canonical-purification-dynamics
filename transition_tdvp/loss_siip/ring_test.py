"""All-word checks of the unconditioned binary projected Sylvester operator."""
import numpy as np

from ..swssb_unconditioned.reference import initial, _mean_event
from ..unified_siip.solver import SolverConfig
from .ring import Adapter, Frame, Train, generator, project, rounded, square


def test_physical_preparations():
    for n in (7, 8):
        for prep in ("iid", "seeded", "edges", "pair"):
            x = Adapter(n, .8, prep).initial()
            ref = initial(n, .5 if prep == "iid" else prep)
            np.testing.assert_allclose(x.mps().dense(), np.sqrt(ref), atol=5.e-14)
            assert x.bond <= 2


def test_frame_operator_source_and_orthogonality():
    rng = np.random.default_rng(492)
    for n, alpha in ((3, 0.), (5, 1.), (7, .8)):
        # A generic signed input with no assumed support or TT structure.
        ranks = [1] + [3]*(n-1) + [1]
        y = Train([rng.normal(size=(a, 2, b)) for a, b in zip(ranks, ranks[1:])])
        x, _ = rounded(y, 3, normalize=True)
        amp = x.mps().dense()
        f = Frame(x)
        basis = np.column_stack([f.decode(v).mps().dense() for v in np.eye(f.dimension)])
        np.testing.assert_allclose(basis.T @ basis, np.eye(f.dimension), atol=1.e-13)
        np.testing.assert_allclose(basis @ f.encode(x), amp, atol=1.e-13)
        w = np.sqrt(2.**n)
        v = rng.normal(size=f.dimension)
        k = 2*f.encode(f.decode(v), [np.sqrt(2.)*a for a in x.a])
        np.testing.assert_allclose(k, 2*w*(basis.T @ (amp*(basis@v))), atol=1.e-12)
        rho = square(x)
        np.testing.assert_allclose(rho.mps().dense(), w*amp**2, atol=1.e-13)
        b = project(f, generator(n, alpha), rho)
        rhs = w*n*(_mean_event(n, alpha) @ (amp**2) - amp**2)
        np.testing.assert_allclose(b, basis.T @ rhs, atol=1.e-12)


def test_force_against_projected_full_word_solve():
    n, alpha = 7, .8
    model = Adapter(n, alpha, "pair")
    x = model.initial()
    f = Frame(x)
    amp = x.mps().dense()
    basis = np.column_stack([f.decode(v).mps().dense() for v in np.eye(f.dimension)])
    k = 2*basis.T @ (amp[:, None]*basis)
    rhs = n*(_mean_event(n, alpha) @ (amp**2) - amp**2)
    expected = basis @ np.linalg.solve(k, basis.T @ rhs)
    expected -= amp*(amp @ expected)
    out, stats = model.force(x, 0., 8, 16, SolverConfig(iterations=48, rtol=1.e-12))
    assert stats["converged"]
    np.testing.assert_allclose(out.mps().dense(), expected, atol=1.e-12)


def test_separate_population_input():
    from .ring_study import population_observer

    for prep in ("pair", "seeded", "edges", "iid"):
        adapter = Adapter(9, .8, prep)
        pop = population_observer(adapter, 24)
        p = pop.dense()
        ref = initial(9, .5 if prep == "iid" else prep)
        np.testing.assert_allclose(p/p.sum(), ref, atol=5.e-14)


def test_shared_startup_resolves_distant_pair():
    from .ring_study import exact_errors, trajectory

    adapter = Adapter(12, .8, "pair")
    baseline, _ = trajectory(adapter, "base", 12)
    refined, cost = trajectory(adapter, "half_first", 12)
    assert exact_errors(adapter, baseline).max() > .01
    assert exact_errors(adapter, refined).max() < .01
    assert cost["forces"] == 27 and cost["bond"] <= 12


def test_first_clock_with_distant_pair():
    """Independent fair sites drop out of the first conditional loss."""
    from ..cmi_loss_lift.swssb import _table, information
    from ..swssb_unconditioned.lift import clock

    law = np.array([[.45, .05], [.05, .45]])
    triple_remote = law[np.arange(8)//2 % 2][None]/4
    kernel = clock(.8, .125)
    info = information(triple_remote, kernel @ triple_remote, kernel)
    p = _table(initial(16, "pair"), 0, 16, 3)
    np.testing.assert_allclose(info, information(p, kernel @ p, kernel), atol=1.e-13)
    np.testing.assert_allclose(info, (.368064207168497, .0802784233245802), atol=1.e-13)
