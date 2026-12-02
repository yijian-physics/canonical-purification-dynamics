"""Fixed-window positive opening of the S120 spin root in its jump basis."""

import numpy as np
from factor_tdvp.tangent_solver import mpo, tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..coherent_long_time.spin import physical_basis


def local_channel(width, h):
    """Reduced physical channel on the polarized product, including both edge noises."""
    bits = np.arange(1 << width)[:, None] >> np.arange(width - 1, -1, -1) & 1
    d = 2 * (bits[:, None, :] - bits[None, :, :])
    rate = (
        d[..., 0] ** 2
        + d[..., -1] ** 2
        + np.sum((d[..., 1:] + d[..., :-1]) ** 2, axis=-1)
    ) / 2
    return np.exp(-h * rate) / (1 << width)


def power(a, exponent, cutoff):
    values, u = np.linalg.eigh(a)
    keep = values > cutoff * max(values)
    return (u[:, keep] * values[keep] ** exponent) @ u[:, keep].T


def split(block, width, cap):
    """Left TT-SVD of a bounded trailing block with a left environment index."""
    dl = len(block)
    cores = []
    for _ in range(width - 1):
        u, s, vh = np.linalg.svd(block.reshape(4 * dl, -1), full_matrices=False)
        k = max(1, min(cap, np.count_nonzero(s > s[0] * 1e-14)))
        cores.append(u[:, :k].reshape(dl, 4, k))
        block = s[:k, None] * vh[:k]
        dl = k
    return cores + [block.reshape(dl, 4, 1)]


def conditional_factor(n, h, width, factor_cap, cutoff=1e-15):
    """Sweep once, appending local conditional fourth-root factors from left to right."""
    if n < 2 or width not in (1, 2, 3, 4, 5) or factor_cap < 1 or h <= 0:
        raise ValueError("invalid physical opening geometry")
    width = min(n, width)
    r = power(local_channel(width, h), 0.25, cutoff)
    factor = split(tn.to_interleaved(r, width).reshape(1, -1), width, factor_cap)
    if width == 1:
        factor *= n
    else:
        inv = power(local_channel(width - 1, h), -0.25, cutoff)
        cond = np.kron(inv, np.eye(2)) @ r
        d = 1 << width
        to_matrix = (
            [0] + list(range(1, 2 * width + 1, 2)) + list(range(2, 2 * width + 1, 2))
        )
        from_matrix = np.argsort(to_matrix)
        unit = np.eye(2).ravel()
        for _ in range(width, n):
            trailing = factor[-width + 1 :]
            block = trailing[0]
            for a in trailing[1:]:
                block = np.tensordot(block, a, axes=([-1], [0]))
            dl = len(block)
            block = (block * unit).reshape([dl] + [2] * (2 * width))
            block = block.transpose(to_matrix).reshape(dl, d, d) @ cond
            block = block.reshape([dl] + [2] * (2 * width)).transpose(from_matrix)
            factor[-width + 1 :] = split(block, width, factor_cap)
    out = tn.MPS(n, max_bond=factor_cap)
    out.tensors = factor
    out.center = n - 1
    return out


def single_block(x):
    """Project onto one flipped physical spin using prefix, suffix and moving environments."""
    cores = physical_basis(x.tensors)
    prefix = [np.ones(1)]
    for a in cores:
        prefix.append(prefix[-1] @ a[:, 0, :])
    suffix = [np.ones(1)]
    for a in reversed(cores):
        suffix.append(a[:, 0, :] @ suffix[-1])
    suffix.reverse()
    a = np.zeros((x.n, x.n))
    for i, c in enumerate(cores):
        a[i, i] = (prefix[i] @ c[:, 3, :] @ suffix[i + 1]).real
        env = prefix[i] @ c[:, 2, :]
        for j in range(i + 1, x.n):
            cp = cores[j]
            a[i, j] = a[j, i] = (env @ cp[:, 1, :] @ suffix[j + 1]).real
            env = env @ cp[:, 0, :]
    return a


def single_correct(factor, h, cap):
    """Restore the physical one-flip opening at small times by a factor congruence."""
    raw = tdvp.multiply(factor, mpo.adjoint(factor))
    block = single_block(raw) / tn.norm(raw)
    # P rho P is taken from the finite channel on the initial vacuum. This
    # subspace approximation retains the leading square-root opening and
    # neglects couplings to higher odd excitation sectors.
    target = single_block(tdvp.channel(tdvp.initial(factor.n), h))
    update = power(target, 0.25, 1e-14) @ power(block, -0.5, 1e-14) - np.eye(factor.n)
    u, s, vh = np.linalg.svd(update, full_matrices=False)
    change = None
    for k, value in enumerate(s):
        if value <= 1e-12:
            break
        term = tn.dyad(value * u[:, k], vh[k])
        change = term if change is None else tdvp.cut(tn.add(change, term), cap)
    if change is None:
        return factor
    change.tensors = list(physical_basis(change.tensors))
    return tdvp.cut(tn.add(factor, tdvp.multiply(change, factor)), cap)


def opening(n, h, cap, width=3, factor_cap=8, single=False):
    """Return the stored opening and the normalized Gram witness for its sign."""
    a = conditional_factor(n, h, width, factor_cap)
    if single and n > width:
        a = single_correct(a, h, factor_cap)
    gram = tdvp.multiply(a, mpo.adjoint(a))
    length = tn.norm(gram)
    if length == 0:
        raise ArithmeticError("empty opening factor")
    gram = tn.scale(gram, 1 / length)
    x = hermitian_round(gram, cap, normalize=True)
    return (
        x,
        tn.scale(a, 1 / np.sqrt(length)),
        dict(
            kind="opening",
            t=h,
            h=h,
            window=min(width, n),
            local_dimension=2 ** min(width, n),
            single_correction=single and n > width,
            factor_bond=a.bond_dimension(),
            gram_bond=gram.bond_dimension(),
            bond=x.bond_dimension(),
            negative_upper=tn.distance(x, gram),
        ),
    )
