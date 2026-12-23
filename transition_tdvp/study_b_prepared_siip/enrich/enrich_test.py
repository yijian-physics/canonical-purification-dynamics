import numpy as np

from .audit import audit
from .probe import defect, old, projector


def test_saved():
    audit()


def test_projector():
    y = old.tt([np.eye(2).reshape(1, 4, 1) / np.sqrt(2.0) for _ in range(5)])
    space = old.make_space(y)
    gen = np.random.default_rng(13)
    a, b = gen.normal(size=(2, space.dimension))
    f = space.frame
    keep, missing, _ = defect.split(f, a)
    P, counts = projector(f, a, 2)
    assert counts == [1] * 4
    assert np.linalg.norm(P(P(b)) - P(b)) < 1.0e-12
    assert abs(a @ P(b) - P(a) @ b) < 1.0e-12
    assert 0 < np.linalg.norm(P(a) - a) < missing
    P0, _ = projector(f, a, 1)
    assert abs(np.linalg.norm(P0(a)) - keep) < 1.0e-12
    Pfull, _ = projector(f, a, 4)
    assert np.linalg.norm(Pfull(a) - a) < 1.0e-12
