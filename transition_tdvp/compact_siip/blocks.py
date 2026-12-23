"""Small-block and separable Galerkin frames for physical MPOs.

The full-core backend trades exponential work space for cheap diagonal
projected systems. No target state, time schedule or conserved charges.
"""

from time import perf_counter
import numpy as np

from ..general_offcritical.solver import solve


def norm(x):
    return np.linalg.norm(x)


class Chart:
    def initial(self):
        return self.x

    def scale(self, x, c):
        return c * x

    def add(self, x, y, c):
        return x + c * y

    def distance(self, x, y):
        return norm(x - y)

    def retract(self, x, cap):
        return x / norm(x), 0.0


class FullCore(Chart):
    """Single moving core, fixed left/right matrix-unit isometries.

    Physical site j has one paired (row, column) index of size four.
    The flanks route these indices unaltered into the central core.
    They cost no explicit storage. Contraction and inverse routing are
    permutations. This is an exponential small-system control.
    """

    def __init__(self, y, source, cutoff=1.0e-5):
        self.n = n = len(y).bit_length() - 1
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("nonnegative finite denominator floor required")
        if y.shape != (2**n, 2**n) or norm(y - y.conj().T) > 1.0e-9:
            raise ValueError("expected physical Hermitian qubit root")
        self.order = np.arange(2 * n).reshape(2, n).T.ravel()
        self.inverse = np.argsort(self.order)
        self.shape = (4 ** (n // 2), 4, 4 ** ((n - 1) // 2))
        self.x = self.pack(y)
        self.source = source
        self.cutoff = cutoff
        self.discarded = self.solve = self.rhs = 0.0
        self.dim_min = y.size

    def pack(self, y):
        return y.reshape((2,) * (2 * self.n)).transpose(self.order).reshape(self.shape)

    def unpack(self, x):
        return x.reshape((2,) * (2 * self.n)).transpose(self.inverse).reshape((2**self.n,) * 2)

    def bond(self, x):
        return max(self.shape[0], self.shape[-1])

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        y = self.unpack(x)
        start = perf_counter()
        rhs = self.source(y @ y)
        mid = perf_counter()
        self.rhs += mid - start
        # Skip identically empty rows of both the stage and the source.
        idx = np.flatnonzero(np.any(y != 0, axis=1) | np.any(rhs != 0, axis=1))
        ix = np.ix_(idx, idx)
        l, u = np.linalg.eigh(y[ix])
        # Orthonormal Hermitian dyads of the instantaneous physical block.
        # Project the source onto the active coordinates BEFORE division.
        z = u.conj().T @ rhs[ix] @ u
        k = l[:, None] + l
        keep = k > 1.0e-14 * max(l)
        b = ((z + z.conj().T) / 2)[keep]
        self.discarded = max(self.discarded, norm(z[~keep]))
        v = np.zeros_like(z)
        v[keep] = b / np.maximum(k[keep], self.cutoff * max(l))
        rel = norm(v[keep] * k[keep] - b) / max(norm(b), 1.0e-30)
        d = np.zeros_like(y, dtype=np.result_type(y, v))
        d[ix] = u @ v @ u.conj().T
        d = (d + d.conj().T) / 2
        d -= np.vdot(y, d).real * y
        self.solve += perf_counter() - mid
        dim = int(keep.sum())
        self.dim_min = min(self.dim_min, dim)
        return self.pack(d), dict(
            matvecs=0, dimension=dim, relative_residual=rel, converged=rel <= solver_cfg.rtol
        )


class ProductSum:
    """Apply physical H and Lindblad operators, e.g. contracted Pauli strings."""

    def __init__(self, H, jumps):
        self.H = H
        self.jumps = [(j, j.getH(), j.getH() @ j) for j in jumps]

    def __call__(self, rho):
        left = -1j * (self.H @ rho) if self.H is not None else np.zeros_like(rho)
        for j, adj, rate in self.jumps:
            left += 0.5 * ((j @ rho) @ adj - rate @ rho)
        return left + left.conj().T


def apply_mpo(cores, rho):
    """Direct contraction fallback for arbitrary qubit Liouvillian rails."""
    n = len(cores)
    order = np.arange(2 * n).reshape(2, n).T.ravel()
    x = rho.reshape((2,) * (2 * n)).transpose(order).reshape((1,) + (4,) * n)
    for a in cores:
        x = np.tensordot(a, x, axes=((0, 2), (0, 1)))
        x = np.moveaxis(x, 0, -1)
    return x.reshape((2,) * (2 * n)).transpose(np.argsort(order)).reshape(rho.shape)


class Separable(Chart):
    """Galerkin frame of product operators for short product-sum channels.

    Input basis contains a product root and trial directions from the
    generator. It need not be orthogonal or invariant. Precontract both
    cubic forms before integration. An element of 'actions' is (weight,
    [f_1,...,f_j]), a product of linear maps acting on density blocks.
    """

    @classmethod
    def from_product(cls, roots, actions):
        # First operator Krylov layer generated from the signed input. Each
        # positive term is a product of CP maps. No channel weights predicted.
        words = [list(roots)]
        for weight, maps in actions:
            if len(maps) != len(roots):
                raise ValueError("one map per physical block")
            if weight > 0:
                words.append([f(y) for f, y in zip(maps, roots)])
        return cls(words, actions)

    def __init__(self, words, actions):
        self.words = words
        size = len(words)
        inner = lambda a, b: np.prod([np.vdot(i, j) for i, j in zip(a, b)])
        gram = np.array([[inner(a, b).real for b in words] for a in words])
        w, u = np.linalg.eigh(gram)
        keep = w > 1.0e-12 * w[-1]
        self.B = u[:, keep] / np.sqrt(w[keep])
        self.x = self.B.T @ gram[:, 0]
        self.x /= norm(self.x)
        self.A = np.empty((size,) * 3)
        self.C = np.empty_like(self.A)
        for i, a in enumerate(words):
            for j, b in enumerate(words):
                prod = [p @ q for p, q in zip(a, b)]
                for k, c in enumerate(words):
                    self.A[k, i, j] = inner(c, prod).real
                    self.C[k, i, j] = sum(
                        g * inner(c, [f(x) for f, x in zip(fs, prod)]) for g, fs in actions
                    ).real
        for data in [self.A, self.C]:
            data[:] = (data + data.transpose(0, 2, 1)) / 2
        self.T, self.L = [
            np.einsum("ijk,ia,jb,kc->abc", p, self.B, self.B, self.B, optimize=True)
            for p in (self.A, self.C)
        ]

    def bond(self, x):
        return len(self.words)

    def open(self, h, iterations=14):
        """Match projected forward Euler density by damped Newton iteration.

        Use an interior seed from the positive trial words. No diagonalization
        of the global density and no exact channel probability.
        """
        y = self.x
        goal = ((self.T + h * self.L) @ y) @ y
        seed = np.ones(len(self.words))
        z = y + 0.02 * np.linalg.lstsq(self.B, seed, rcond=None)[0]
        for _ in range(iterations):
            r = goal - (self.T @ z) @ z
            if norm(r) < 1.0e-13:
                break
            delta = np.linalg.lstsq(2 * (self.T @ z), r, rcond=1.0e-12)[0]
            for a in 2.0 ** (-np.arange(12)):
                test = z + a * delta
                if norm(goal - (self.T @ test) @ test) < norm(r):
                    z = test
                    break
        if norm(goal - (self.T @ z) @ z) > 1.0e-9:
            raise ArithmeticError("Galerkin opening failed")
        self.x = z / norm(z)
        return self.x

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        k = 2 * (self.T @ x)
        b = (self.L @ x) @ x
        v, info = solve(lambda z: k @ z, b, config=solver_cfg)
        info.update(dimension=len(x))
        return v - np.dot(x, v) * x, info
