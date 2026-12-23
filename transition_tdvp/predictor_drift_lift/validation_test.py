"""Independent controls for density blindness, spectral support and score boundaries."""

import numpy as np
from .response import estimate, paired, matrices
from .solver import old, norm
from .audit import coverage


def test_invisible_signed_direction():
    # The state is proportional to cos(t) I ⊗ I + sin(t) Z ⊗ Z. The reduced
    # physical state stays maximally mixed for all t, although the root moves.
    I, Z = np.eye(2), np.diag([1.0, -1.0])
    t = 0.3
    c, s = np.cos(t), np.sin(t)

    def blocks(a):
        return paired(np.stack((np.cos(a) * I, np.sin(a) * Z)) / np.sqrt(2), np.empty((1, 4, 2)), 1)

    x = blocks(t)
    dx = blocks(t + np.pi / 2)
    F = np.diag([-s / c, c / s])
    assert norm(old.marginal(x, 1) - I / 2) < 1e-14
    assert norm(old.marginal(blocks(t + 0.04), 1) - old.marginal(x, 1)) < 1e-14
    assert norm(x @ F - dx) < 1e-14 and abs(norm(dx) - 1) < 1e-14
    assert abs(np.vdot(x, dx)) < 1e-14
    # A unitary supported to the left alone cannot alter the exterior Gram.
    assert norm(x[0].conj().T @ dx[0] + dx[0].conj().T @ x[0]) > 0.5


def test_degenerate_and_pure_output():
    for k in (1, 2):
        d = 2**k
        eye = np.eye(d)
        x = paired((eye / np.sqrt(d))[None], np.empty((1, d * d, 1)), k)
        reset = [np.outer(eye[0], v) for v in eye]
        for ops, root in [([eye], eye / np.sqrt(d)), (reset, reset[0])]:
            z, info = estimate(x, k, ops, alpha=1)
            assert norm(matrices(z, k)[0] - root) < 1e-11
            assert abs(info["condition"] - 1) < 1e-12
            assert info["null_rhs"] < 1e-14 and info["near_null"] < 1e-14


def test_release_boundaries():
    assert coverage(576, 6, 17, 3, 3, 2)
    assert not coverage(576, 5, 17, 3, 3, 2)
    assert not coverage(576, 18, 18, 1, 3, 2)
    assert coverage(184, 0, 9, 3, 5, 5)
    assert not coverage(184, 10, 10, 3, 5, 5)
    assert coverage(240, 0, 12, 3, 5, 5)
    assert not coverage(240, 0, 12, 3.0001, 5, 5)
