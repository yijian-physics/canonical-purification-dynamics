"""Rank opening from overlapping physical channel marginals."""

from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import mpo, tn

from ..pump_scaling.kernels import round_root
from ..scalable_siip.spin_open import split
from .opening import normalized_gram


def power(a, exponent, cutoff):
    """Spectral power on the supported subspace of a Hermitian marginal."""
    values, basis = np.linalg.eigh(a)
    keep = values > cutoff * max(values)
    return (basis[:, keep] * values[keep] ** exponent) @ basis[:, keep].conj().T


def _sweep(n, width, factor_bond, local, transition):
    """Append one site at a time using a fixed conditional on the trailing window."""
    cores = split(tn.to_interleaved(local, width).reshape(1, -1), width, factor_bond)
    if n > width:
        perm = [0, *range(1, 2 * width + 1, 2), *range(2, 2 * width + 1, 2)]
        rev = np.argsort(perm)
        d = 1 << width
        for _ in range(width, n):
            first = len(cores) - width + 1
            block = cores[first]
            for core in cores[first + 1 :]:
                block = np.tensordot(block, core, axes=(-1, 0))
            dims = [len(block), *([2] * (2 * width))]
            enlarged = (
                (block * np.eye(2).ravel())
                .reshape(dims)
                .transpose(perm)
                .reshape(-1, d, d)
            )
            out = (enlarged @ transition).reshape(dims).transpose(rev)
            cores[first:] = split(out, width, factor_bond)
    h = tn.MPS(n, max_bond=factor_bond)
    h.tensors, h.center = cores, n - 1
    return h


def conditional_factor(n, marginal, width, factor_bond):
    """Factor from normalized, translation-independent open-chain channel marginals."""
    width = min(n, width)
    if n < 2 or width < 2 or factor_bond < 1:
        raise ValueError("invalid physical opening geometry")
    local = power(marginal(width), 0.25, 1e-15)
    transition = None
    if n > width:
        previous = power(marginal(width - 1), -0.25, 1e-15)
        transition = np.kron(previous, np.eye(2)) @ local
    return _sweep(n, width, factor_bond, local, transition)


def conditional_gram(n, marginal, width, factor_bond, cap, strict=False):
    """Return the normalized positive Gram or a measured signed compression of it."""
    start = perf_counter()
    if cap < 1:
        raise ValueError("invalid root bond")
    factor = conditional_factor(n, marginal, width, factor_bond)
    if strict:
        x, _ = normalized_gram(factor, cap)
        cut = 0.0
    else:
        gram = mpo.multiply(factor, mpo.adjoint(factor))
        x, cut = round_root(gram, cap)
    return x, {
        "compression": cut,
        "negative_upper": cut,
        "window": min(n, width),
        "local_dimension": 1 << min(n, width),
        "factor_bond": factor.bond_dimension(),
        "gram_bond": factor.bond_dimension() ** 2,
        "bond": x.bond_dimension(),
        "strict": strict,
        "seconds_open": perf_counter() - start,
    }


def positive_shift(x, displacement):
    """Lift a Hermitian compression by its distance from a positive parent.

    Weyl's bound gives lambda_min(x) >= -displacement. Adding displacement I
    costs one MPO bond. The Frobenius correction grows as 2**(n/2).
    """
    if not np.isfinite(displacement) or displacement < 0.0:
        raise ValueError("invalid Gram displacement")
    if displacement == 0.0:
        return x, 0.0
    identity = tn.MPS(x.n, max_bond=1)
    identity.tensors = [np.eye(2).reshape(1, 4, 1)] * x.n
    identity.center = x.n - 1
    shifted = tn.add(x, identity, beta=displacement)
    shifted = tn.scale(shifted, 1 / tn.norm(shifted))
    return shifted, tn.distance(x, shifted)
