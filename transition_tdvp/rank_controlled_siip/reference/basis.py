"""Independent, small interacting-chain observer. Never import from the optimizer.

For m pairs of bond spins and 2*m+1 physical spins the isometry maps each
bond-bit string x to x XOR (x << 1). The reachable physical sector starts
at zero. A physical nearest-neighbor flip toggles one bond spin, while an
even-site field reads the product of Z's on the associated two bond spins.
The interaction between neighboring fields is included without splitting.

Within each pair the Bell basis order is 0+, 1+, 0-, 1-, with
0±=(00±11)/sqrt(2), 1±=(01±10)/sqrt(2). The last Bell vector is
exchange-odd. The sum of the two X jumps, their Hamiltonian and the
diagonal terms preserve exchange-invariant operators. Thus each local
operator is a 3x3 matrix plus a scalar, with ten retained coordinates.
This symmetry is used only for independent observation.
"""

import numpy as np
from scipy.special import jv

KEEP = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 15])
U = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, -1], [1, 0, -1, 0]], float) / np.sqrt(2.0)
_F = np.array([1, 1, -1, -1])
F = np.outer(_F, _F).ravel()[KEEP]
_Z = np.array([1, -1, 1, -1])
_TRACE = np.eye(4).ravel()[KEEP]
_VAC = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0])
_inverse = np.kron(U, U)[:, KEEP].reshape(2, 2, 2, 2, 10).transpose(0, 2, 1, 3, 4).reshape(16, 10)


def _local():
    eye = np.eye(4)
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    x = np.kron(np.eye(2), X)
    h = np.diag(0.8 * _Z)
    full = np.zeros((16, 16), complex)
    for a in (x, x * _F):
        h += a
        full += 0.15 * (np.kron(a, a) - np.eye(16))
    full -= 1j * (np.kron(h, eye) - np.kron(eye, h.T))
    return full[np.ix_(KEEP, KEEP)]


def _step(m, V):
    local = _local()
    a, b = _Z[KEEP // 4], _Z[KEEP % 4]
    c = -1j * V * (np.outer(a, a) - np.outer(b, b))
    diag = np.zeros((10,) * m, complex)
    for i in range(m - 1):
        diag += c.reshape((1,) * i + (10, 10) + (1,) * (m - i - 2))

    def action(x):
        y = diag * x
        for i in range(m):
            z = x.reshape(10**i, 10, -1)
            y.reshape(z.shape)[:] += local @ z
        return y

    return action


def trace(x):
    for _ in range(x.ndim):
        x = _TRACE @ x.reshape(10, -1)
    return x.item()


def density(m, t, V=0.5):
    """Compute a physical density by coupled exponential action, shape (10,)*m."""
    if not (1 <= m <= 6 and t >= 0):
        raise ValueError("observer expects 1–6 pairs and nonnegative time")
    action = _step(m, V)
    x = np.array(1.0, complex)
    for _ in range(m):
        x = np.multiply.outer(x, _VAC)
    if t == 0:
        return x
    # Chebyshev expansion of exp(-i t K), K=i*Liouvillian. The real
    # spectral band is bounded by twice the sum of local H norms.
    radius = 2.4 * (m * np.hypot(2.0, 0.8) + (m - 1) * abs(V))
    scale = 1j / radius
    arg = radius * t
    prev = x
    cur = scale * action(prev)
    out = jv(0, arg) * prev - 2j * jv(1, arg) * cur
    for k in range(2, 256):
        prev, cur = cur, 2 * scale * action(cur) - prev
        weight = 2 * (-1j) ** k * jv(k, arg)
        out += weight * cur
        if k > arg and abs(weight) * np.linalg.norm(cur) < 2.0e-16:
            break
    else:
        raise ArithmeticError("exponential expansion did not settle")
    if abs(trace(out) - 1) > 1.0e-10:
        raise ArithmeticError("density trace drift")
    return out


def bath(a, probabilities):
    """Physical bath probability for each of m channels, before taking a root."""
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (a.ndim,) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("one probability per pair")
    z = a.copy()
    for i, v in enumerate(p):
        z.reshape(10**i, 10, -1)[:] *= (1.0 - v + v * F)[None, :, None]
    return z


def _blocks(m):
    for mask in range(2**m):
        ix = tuple(9 if mask >> j & 1 else slice(0, 9) for j in range(m))
        k = m - bin(mask).count("1")
        perm = [*range(0, 2 * k, 2), *range(1, 2 * k, 2)]
        yield ix, k, perm


def principal(a, probabilities=None, exponent=0.5):
    """Principal root in the same compact interleaved coordinates."""
    if probabilities is not None:
        a = bath(a, probabilities)
    m = a.ndim
    out = np.empty_like(a)
    for ix, k, perm in _blocks(m):
        matrix = a[ix].reshape((3,) * (2 * k)).transpose(perm).reshape((3**k,) * 2)
        if np.linalg.norm(matrix - matrix.T.conj()) > 1.0e-11:
            raise ArithmeticError("non-Hermitian block")
        w, v = np.linalg.eigh((matrix + matrix.T.conj()) / 2.0)
        if w[0] < -1.0e-11:
            raise ArithmeticError("negative reference density")
        y = (v * np.maximum(w, 0.0) ** exponent) @ v.conj().T
        out[ix] = (
            y.reshape((3,) * (2 * k)).transpose(np.argsort(perm).astype(int)).reshape((9,) * k)
        )
    if exponent == 0.5 and abs(np.linalg.norm(out) - 1) > 2.0e-10:
        raise ArithmeticError("principal root norm drift")
    return out


def to_tt(y, tol=0.0):
    """Compact ten-entry TT, truncating each relative singular tail at tol."""
    out = []
    a = y
    r = 1
    for _ in range(y.ndim - 1):
        u, s, v = np.linalg.svd(a.reshape(10 * r, -1), full_matrices=False)
        k = max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > (tol * np.linalg.norm(s)) ** 2)))
        out.append(u[:, :k].reshape(r, 10, k))
        a = s[:k, None] * v[:k]
        r = k
    return out + [a.reshape(r, 10, 1)]


def embed(cores):
    """Push the compact TT into the physical spin pairs through the isometry."""
    copy = np.bitwise_xor(np.arange(4)[:, None], np.arange(4)[None, :])
    delta = (copy[:, :, None] == np.arange(4)[None, None, :]).astype(float)
    out = [delta[:1]]
    for j, t in enumerate(cores):
        r, _, q = t.shape
        if max(r, q) > 400:
            raise MemoryError("use a positive tail threshold for physical export")
        a = (_inverse @ t).reshape(r, 4, 4, q)
        a = np.einsum("axyd,xpy->axpdy", a, delta)
        out.append(a.reshape(r * 4, 4, q * 4))
        if j + 1 < len(cores):
            out.append(np.kron(np.eye(q)[:, None, :], delta))
    return out + [delta[:, :, :1]]


def to_physical(y, tol=0.0):
    """Full spin MPO for small dense controls. Set tol>0 at m=6 for memory."""
    return embed(to_tt(y, tol))
