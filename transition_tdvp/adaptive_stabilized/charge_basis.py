"""Sparse form of the real Hermitian coordinates used in the odd-sector retractor."""
import numpy as np
from scipy.sparse import csc_matrix


def sparse_real_basis(conjugate):
    """Isometry with original column ordering for a conjugate permutation involution.

    A fixed point supplies one real coordinate. A swapped pair supplies a
    symmetric real and an antisymmetric imaginary coordinate at consecutive
    columns. Each row and column has at most two nonzero entries.
    """
    conjugate=np.asarray(conjugate)
    indices=np.arange(len(conjugate))
    heads=indices[indices<=conjugate]
    partners=conjugate[heads]
    paired=heads<partners
    width=1+paired.astype(int)
    start=np.cumsum(width)-width
    single=heads[~paired]
    base=start[paired]
    i,j=heads[paired],partners[paired]
    scale=np.ones(len(base))/np.sqrt(2.)
    rows=np.concatenate((single,i,j,i,j))
    cols=np.concatenate((start[~paired],base,base,base+1,base+1))
    data=np.concatenate((np.ones(len(single)),scale,scale,1j*scale,-1j*scale))
    return csc_matrix((data,(rows,cols)),shape=(len(indices),len(indices)))
