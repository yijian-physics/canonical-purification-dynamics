"""Leading Puiseux velocity estimated from the current root near polarized rank opening."""

from copy import copy
import numpy as np
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..coherent_long_time.spin import physical_basis


def excitation_prior(x, t, cap, period=9):
    """Scale each z-basis element by an estimate of max(n_out,n_in)/(2t).

    The total count is exact. The absolute difference uses its shortest residue
    modulo period, exactly for the low-excitation blocks. Both are bounded-rank
    Schur multipliers; the result is a current-stage Krylov initial guess.
    """
    if period < 3 or period % 2 == 0 or t <= 0:
        raise ValueError("odd period and positive time required")
    y = copy(x)
    y.tensors = list(physical_basis(x.tensors))
    total = np.array([0.0, 1.0, 1.0, 2.0])
    delta = np.array([0, -1, 1, 0])
    clock = np.zeros((2, 4, 2))
    clock[0, :, 0] = clock[1, :, 1] = 1
    clock[0, :, 1] = total
    ops = [clock] * x.n
    ops[0] = clock[:1]
    ops[-1] = clock[:, :, 1:]
    first = tdvp.apply_diagonal(y, ops)
    ops = []
    for j in range(x.n):
        left = 1 if j == 0 else period
        right = 1 if j + 1 == x.n else period
        core = np.zeros((left, 4, right))
        for i in range(left):
            next_state = (i + delta) % period
            if right == 1:
                core[i, :, 0] = np.minimum(next_state, period - next_state)
            else:
                core[i, np.arange(4), next_state] = 1.0
        ops.append(core)
    both = tdvp.cut(tn.add(first, tdvp.apply_diagonal(y, ops)), cap)
    both.tensors = list(physical_basis(both.tensors))
    f = tn.scale(both, 1 / (4 * t))
    return hermitian_round(tn.add(f, x, beta=-tn.overlap(x, f).real), cap)
