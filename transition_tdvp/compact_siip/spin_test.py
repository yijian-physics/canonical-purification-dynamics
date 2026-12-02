"""Regression checks for the positive opening and finite-channel observer."""

from functools import reduce

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix

from ..offcritical_siip.spin import local_channel
from ..offcritical_siip.spin_score import dense_blocks, dense_root
from .spin_open import conditional_gram


def test_uniform_complex_product_gram():
    u = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    rho = (u * [0.73, 0.27]) @ u.conj().T
    root = (u * np.sqrt([0.73, 0.27])) @ u.conj().T

    def marginal(width):
        return reduce(np.kron, [rho] * width)

    x, r = conditional_gram(6, marginal, 3, 2, 4, strict=True)
    assert r["compression"] == 0
    np.testing.assert_allclose(matrix(x), reduce(np.kron, [root] * 6), atol=3e-12)


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_finite_size_opening_and_reference(gamma):
    n, t = 4, 0.04
    xx, r = conditional_gram(
        n, lambda w: local_channel(w, t, gamma), n, 16, 256, strict=True
    )
    assert r["negative_upper"] == 0
    expected = dense_root(n, t, gamma)
    np.testing.assert_allclose(matrix(xx), expected, atol=3e-12)
    np.testing.assert_allclose(dense_blocks(n, t, gamma), expected, atol=3e-12)


def test_signed_compression_from_positive_gram():
    n, t = 6, 0.01
    marginal = lambda w: local_channel(w, t, 1.0)
    x, r = conditional_gram(n, marginal, 5, 4, 5)
    y, _ = conditional_gram(n, marginal, 5, 4, 16, strict=True)
    np.testing.assert_allclose(
        np.linalg.norm(matrix(x) - matrix(y)), r["compression"], atol=2e-12
    )
    assert min(np.linalg.eigvalsh(matrix(x))) >= -r["negative_upper"] - 2e-12
    with pytest.raises(ValueError):
        conditional_gram(n, marginal, 5, 4, 5, strict=True)


def test_positive_default_and_direct_source():
    from ..pump_scaling.kernels import make_space
    from ..unified_siip.spin import projected_source
    from .spin import Adapter

    model = Adapter(n=6, gamma=1.0, window=5)
    x, info = model.open(0.01, 4, 8)
    assert info["strict"] and info["negative_upper"] == 0.0
    assert info["opening_cut_cap"] == 6
    assert x.bond_dimension() <= 7
    assert min(np.linalg.eigvalsh(matrix(x))) >= -2e-12
    space = make_space(x)
    np.testing.assert_allclose(
        model.source(x, space), projected_source(x, space, model.gamma), atol=2e-12
    )
