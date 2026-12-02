"""Positive semidefinite physical root from a finite-channel factor."""

import numpy as np
from factor_tdvp.tangent_solver import mpo, tn


def normalized_gram(factor, opening_cap):
    """Return normalized H H† and its original norm, with no cut after squaring."""
    if factor.bond_dimension() ** 2 > opening_cap:
        raise ValueError("the squared factor bond exceeds the opening cap")
    root = mpo.multiply(factor, mpo.adjoint(factor))
    norm = float(tn.norm(root))
    if not np.isfinite(norm) or norm <= 0:
        raise ArithmeticError("zero or nonfinite opening Gram")
    return tn.scale(root, 1 / norm), norm
