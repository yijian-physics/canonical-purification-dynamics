"""Strictly local open spin realization of Eq. (4), arXiv:2610.18983."""
from copy import copy
from functools import cached_property

import numpy as np
from scipy import sparse

from .coherent import _CREATE, _I, _X, _marginal, _super, entropy, make_fermion


_IY = np.array([[0., 1.], [-1., 0.]])
# Every triplet begins at an even spin. sigma^- = |1><0| in the Z basis.
_TERMS = ((_CREATE, _X, _I), (_I, _IY, _CREATE))


class AuxiliarySpin:
    def __init__(self, n):
        if not isinstance(n, (int, np.integer)) or n < 2 or n % 2:
            raise ValueError("Eq. (4) requires an even positive number of spins")
        self.n, self.cells = n, n // 2
        self.fermions = make_fermion(self.cells)

    @cached_property
    def initial_density(self):
        local = np.diag([.5, .5, 0., 0.])  # physical vacuum times mixed auxiliary
        rho = np.array([[1.]])
        for _ in range(self.cells):
            rho = np.kron(rho, local)
        return rho

    @cached_property
    def jumps(self):
        local = sum(np.kron(a, np.kron(b, c)) for a, b, c in _TERMS)
        jumps = []
        for first in range(0, self.n - 2, 2):
            left, right = sparse.eye(2**first), sparse.eye(2**(self.n-first-3))
            j = sparse.kron(left, sparse.kron(local, right, format="csr"), format="csr")
            jumps.append((j, j.T @ j))
        return jumps

    def rhs(self, rho):
        out = np.zeros_like(rho, dtype=np.result_type(rho, float))
        for j, k in self.jumps:
            out += j @ rho @ j.T - .5 * (k @ rho + rho @ k)
        return out

    @cached_property
    def _generator_cores(self):
        # Each word is a product of three one-site superoperators. At even
        # sites a path can start or finish a word. At odd sites it continues.
        words = []
        for left in _TERMS:
            for right in _TERMS:
                words.append(tuple(_super(a, b.T) for a, b in zip(left, right)))
                op = tuple(b.T @ a for a, b in zip(left, right))
                for term in (tuple(_super(k, _I) for k in op), tuple(_super(_I, k) for k in op)):
                    words.append((-.5*term[0], *term[1:]))
        d = len(words) + 2
        even = np.zeros((d, 4, 4, d))
        odd = np.zeros_like(even)
        for core in (even, odd):
            core[0, :, :, 0] = core[-1, :, :, -1] = np.eye(4)
        for k, (a, b, c) in enumerate(words, 1):
            even[0, :, :, k], odd[k, :, :, k], even[k, :, :, -1] = a, b, c
        return even, odd

    def mpo_rhs(self, rho):
        if rho.n != self.n:
            raise ValueError("MPO length does not match generator")
        out = copy(rho)
        out.tensors = []
        for j, a in enumerate(rho.tensors):
            w = self._generator_cores[j % 2]
            if j == 0:
                w = w[:1]
            if j == self.n - 1:
                w = w[:, :, :, -1:]
            block = np.einsum("poiq,lir->ploqr", w, a, optimize=True)
            out.tensors.append(block.reshape(w.shape[0]*a.shape[0], 4, w.shape[-1]*a.shape[-1]))
        out.center = self.n-1
        out.max_bond = max(core.shape[-1] for core in out.tensors)
        return out

    @cached_property
    def _embedding(self):
        # Start with the Fock order (p0,p1,...,a0,a1,...). Interleaving
        # crosses occupied a_j with each occupied p_k for k>j. These signs
        # matter even though the auxiliary state is maximally mixed.
        labels = np.arange(2**self.cells)
        bits = (labels[:, None] >> np.arange(self.cells-1, -1, -1)) & 1
        shifts = 2**np.arange(self.n-2, -1, -2)
        positions = bits @ shifts
        phys_right = bits.sum(axis=1)[:, None] - np.cumsum(bits, axis=1)
        for_aux = []
        for aux, aux_bits in zip(positions, bits):
            signs = 1 - 2*((phys_right @ aux_bits) % 2)
            for_aux.append((2*positions + aux, signs))
        return for_aux

    def _embed(self, matrix, scale):
        out = np.zeros((2**self.n, 2**self.n), dtype=matrix.dtype)
        for indices, signs in self._embedding:
            out[np.ix_(indices, indices)] = matrix * signs[:, None] * signs[None, :] * scale
        return out

    def reference(self, t):
        return self._embed(self.fermions.reference(t), 2.**(-self.cells))

    def reference_root(self, t):
        return self._embed(self.fermions.reference_root(t), 2.**(-self.cells/2))

    def observables(self, rho):
        def interval(start, length):
            return entropy(_marginal(rho, self.n, 2*start, 2*length))
        result = {}
        for b in range(1, self.cells-1):
            j = (self.cells-b-2)//2
            result[str(b)] = (interval(j,b+1) + interval(j+1,b+1)
                              - interval(j+1,b) - interval(j,b+2))
        return {"cmi": result}


def make_auxiliary_spin(n):
    return AuxiliarySpin(n)
