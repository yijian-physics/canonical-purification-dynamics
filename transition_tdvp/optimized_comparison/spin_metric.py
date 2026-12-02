"""Positive inverse Sylvester metric from the current on-site density spectra."""

import numpy as np
from factor_tdvp.tangent_solver import mpo


def local_spectrum(x, shift=0.0):
    """Inverse of {X_product,.}+shift I on a bounded saturated chart.

    All local eigenvectors/spectra are taken from X X†. Their Kronecker
    product approximates the numerical root and is used only in this
    preconditioner. No physical future state or inverse of X is computed.
    """
    if x.n > 7 or shift < 0:
        raise ValueError(
            "local-spectrum metric needs at most seven sites and nonnegative shift"
        )
    basis = np.ones((1, 1))
    spectrum = np.ones(1)
    for local in mpo.one_site_marginals(x):
        w, u = np.linalg.eigh(local)
        basis = np.kron(basis, u)
        spectrum = np.kron(spectrum, np.sqrt(np.maximum(w, 1e-12)))
    basis = np.real_if_close(basis)
    amplitudes = spectrum[:, None] + spectrum[None, :] + shift
    inverse = 1.0 / np.maximum(amplitudes, 1e-14)

    def apply(source):
        a = basis.conj().T @ source @ basis
        return basis @ (inverse * a) @ basis.conj().T

    return apply


def count_ops(x, period=9):
    """Matrix-product inverse metric in physical paired out/in coordinates.

    A compact counter stores the difference in local occupations modulo an
    odd period. Its terminal weight is strictly positive on every residue.
    The site spectra share their geometric mean, while retaining individual
    eigenvectors. The denominator is exact for this separable surrogate
    when the two occupations differ by at most (period-1)/2.
    """
    if period < 3 or period % 2 == 0:
        raise ValueError("charge difference period must be odd and at least three")
    sites = [np.linalg.eigh(a) for a in mpo.one_site_marginals(x)]
    logs = np.mean([0.5 * np.log(np.maximum(v, 1e-12)) for v, _ in sites], axis=0)
    # Overall inverse scaling has no effect on exact Krylov subspaces.
    # Limit the modeled condition number of the inverse metric so that
    # every eigenvalue remains at least order 1e-10 after normalization.
    contrast = min(float(logs[1] - logs[0]), np.log(1e10) / x.n)
    w = np.array([1.0, np.exp(-contrast / 2)])
    local = np.outer(w, w).ravel()
    delta = np.array([0, 1, -1, 0])

    def weight(k):
        m = k % period
        return 1.0 / np.cosh(0.5 * contrast * min(m, period - m))

    cores = []
    previous = [0]
    for j, (_, u) in enumerate(sites):
        final = j == x.n - 1
        nxt = (
            [0]
            if final
            else sorted({(k + d) % period for k in previous for d in delta})
        )
        addr = {k: i for i, k in enumerate(nxt)}
        block = np.zeros((len(previous), 4, len(nxt)))
        for i, k in enumerate(previous):
            for p, d in enumerate(delta):
                if final:
                    block[i, p, 0] = local[p] * weight(k + d)
                else:
                    block[i, p, addr[(k + d) % period]] = local[p]
        back = np.kron(u, u.conj())
        core = np.einsum("vp,apb,wp->avwb", back, block, back.conj(), optimize=True)
        cores.append(np.real_if_close(core))
        previous = nxt
    return cores


def count_metric(x, period=9):
    """Apply the unrounded, isometric-basis Schur metric to a physical MPO."""
    from copy import copy

    ops = count_ops(x, period)

    def apply(y):
        out = copy(y)
        out.tensors = []
        for c, b in zip(ops, y.tensors):
            v = np.einsum("apqb,lqr->alpbr", c, b, optimize=True)
            out.tensors.append(v.reshape(c.shape[0] * b.shape[0], 4, -1))
        out.max_bond = out.bond_dimension()
        out.center = y.n - 1
        return out

    return apply
