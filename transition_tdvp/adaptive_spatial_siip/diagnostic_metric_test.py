"""Controls for physical residuals, projector geometry and Jacobi diagonals."""

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix_to_mpo
from galerkin_sylvester_tdvp.tangent_frame import TangentFrame

from ..compact_siip import site
from ..compact_siip.blocks import apply_mpo
from ..compact_siip.real_action import RealAction
from ..dynamical_markov.model import generator, terms
from ..dynamical_markov.spatial_residual import relative_residual
from ..pump_scaling.kernels import _pauli, make_space
from .diagnostic import dense
from .diagnostic_metric import diagonal
from .diagnostic_residual import insertions, local, physical, train
from .transfer import physical_generator


def fixture(n):
    rng = np.random.default_rng(229)
    ranks = [1, 2, 3, 4, 2, 1][:n] + [1]

    def random():
        x = [rng.normal(size=(a, 4, b)) for a, b in zip(ranks, ranks[1:])]
        x[0] /= site.norm(x)
        return x

    return random(), random()


@pytest.mark.parametrize("name", ["S120", "SWSSB", "pump"])
def test_full_projected_and_innovations(name):
    n = 5
    y, v = fixture(n)
    gen = physical_generator(name, n)
    matrix = dense(y)
    force = dense(v)
    a, b = site.physical(y), site.physical(v)
    rhs = apply_mpo(gen, matrix @ matrix)
    reference = rhs - matrix @ force - force @ matrix
    full = physical(a, b, gen)
    assert abs(np.linalg.norm(reference) - full["full_abs"]) < 1.0e-11
    assert abs(np.linalg.norm(rhs) - full["rhs"]) < 1.0e-11
    scores = local(a, b, gen)
    p, _ = _pauli(train(a))
    probe, _ = _pauli(matrix_to_mpo(reference, n))
    for mode, k in [("one", "retained"), ("two", "local_abs")]:
        f = TangentFrame(p, mode)
        assert np.linalg.norm(f.encode(probe)) == pytest.approx(scores[k], abs=1.0e-11)
    assert scores["missing"] ** 2 + scores["retained"] ** 2 == pytest.approx(
        scores["local_abs"] ** 2
    )
    with pytest.raises(MemoryError):
        physical(a, b, gen, max_elements=1)


def test_site_predictor_insertion_train():
    n = 5
    H, L = terms(n, 0.5)
    y = site.opening([[1.0, 0.0]] * n, H, L, 0.001)
    velocities = site.field(y, H, L, [])
    target = relative_residual(y, velocities, H, L)
    a = site.physical(y)
    b = insertions(a, {i: site.physical([v])[0] for i, v in velocities.items()})
    score = physical(a, b, generator(n, H, L))
    assert abs(target - score["full"]) < 1.0e-11


def test_jacobi_with_unfilled_outer_blocks():
    x = train(site.physical(fixture(4)[0]))
    z = make_space(x)
    a = RealAction(z, x)
    d = diagonal(z, x)
    control = np.array([a(v)[k] for k, v in enumerate(np.eye(z.dimension))])
    assert np.max(abs(control - d)) < 1.0e-12
