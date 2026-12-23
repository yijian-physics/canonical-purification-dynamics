"""Checks the offline signed-error inner product including all leaked coordinates."""

import numpy as np
from .restarts import Vector, ratio
from ..multilayer_scaling import compact, driven, restart


def test_outside_sector_cross_term():
    # Arbitrary complex physical operators and two different target roots.
    obs = compact.Observer(7, 0.5, 0.01)
    rng = np.random.default_rng(573)

    def sample():
        ranks = [1, 3, 5, 3, 4, 3, 3, 1]
        y = [
            rng.normal(size=(l, 4, r)) + 1j * rng.normal(size=(l, 4, r))
            for l, r in zip(ranks, ranks[1:])
        ]
        y[0] /= np.linalg.norm(driven.matrix(y))
        return Vector(obs, y), driven.matrix(y) - restart.target(obs)

    a, x = sample()
    obs.step(2, 0.013)
    b, z = sample()
    assert abs(a.size - np.linalg.norm(x)) < 1.0e-11
    assert abs(b.size - np.linalg.norm(z)) < 1.0e-11
    assert abs(a.dot(b) - np.vdot(x, z).real) < 1.0e-11
    assert abs(a.cos(b) - restart.cosine(x, z)) < 1.0e-11
    assert ratio(0.0, 1.0e-9, 1.0) is None
    assert ratio(-1.0, 1.0, 1.0) == -1.0
