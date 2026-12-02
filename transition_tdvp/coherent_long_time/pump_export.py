"""Physical-site MPO export by locally disentangling the root's doubled Slater state."""

import numpy as np
from factor_tdvp.tangent_solver import tn


def _rotate_rows(a, j, rot):
    a[j : j + 2] = rot @ a[j : j + 2]


def _extract(orbitals, window, local_tol):
    """Project one rotated mode at a time and retain a global determinant audit."""
    basis = orbitals.copy()
    sites, particles = basis.shape
    corr = basis @ basis.T
    gates, bits = [], []
    remaining = particles
    for j in range(sites):
        # Start with the smallest block that resolves a nearly certain occupation.
        # The conditional correlation of the unresolved segment remains a projector.
        extent = min(window, sites - j)
        for width in range(1, extent + 1):
            vals, vecs = np.linalg.eigh(corr[:width, :width])
            pick = 0 if vals[0] < 1.0 - vals[-1] else -1
            if min(vals[pick], 1.0 - vals[pick]) <= local_tol or width == extent:
                break
        v = vecs[:, pick].copy()
        for k in range(width - 1, 0, -1):
            r = np.hypot(v[k - 1], v[k])
            if r == 0 or v[k] == 0:
                continue
            c, s = v[k - 1] / r, v[k] / r
            rot = np.array([[c, s], [-s, c]])
            _rotate_rows(corr, k - 1, rot)
            corr[:, k - 1 : k + 1] = corr[:, k - 1 : k + 1] @ rot.T
            _rotate_rows(basis, j + k - 1, rot)
            gates.append((j + k - 1, rot.T))
            v[k - 1 : k + 1] = (r, 0.0)
        probability = float(np.clip(corr[0, 0], 0.0, 1.0))
        bit = int(probability > 0.5)
        if remaining == 0 or remaining == sites - j:
            bit = int(remaining != 0)
        keep = probability if bit else 1.0 - probability
        if keep <= 0:
            raise ArithmeticError("the chosen conditional occupation has vanished")
        bits.append(bit)
        remaining -= bit
        cross = corr[1:, 0]
        corr = corr[1:, 1:] + (1 - 2 * bit) * np.outer(cross, cross) / keep
        corr = 0.5 * (corr + corr.T)
    occ = np.asarray(bits, dtype=bool)
    sign, logdet = np.linalg.slogdet(basis[occ])
    if sign == 0:
        raise ArithmeticError("oriented Slater overlap is zero")
    # The excluded (complementary) rows give sine principal angles to the
    # product Slater. This remains accurate when det(Q_occ) rounds to unity.
    sins = np.linalg.svd(basis[~occ], compute_uv=False)
    if np.max(sins, initial=0.0) < 0.99:
        logdet = 0.5 * np.log1p(-sins * sins).sum()
    distance = np.sqrt(-2 * np.expm1(min(0.0, logdet)))
    return bits, gates, sign, float(distance)


def _spin_basis(train):
    """Undo the ancilla particle-hole map with its fermionic sign string."""
    out = tn.MPS(train.n, max_bond=2 * train.max_bond)
    cores = []
    for i, core in enumerate(train.tensors):
        left, _, right = core.shape
        nl, nr = 1 if i == 0 else 2, 1 if i + 1 == train.n else 2
        block = np.zeros((nl, left, 4, nr, right), dtype=core.dtype)
        for prev in range(nl):
            for p in (0, 1):
                for bra in (0, 1):
                    dest = (prev ^ bra) if nr == 2 else 0
                    sign = -1.0 if (p ^ bra) and ((i + prev) % 2) else 1.0
                    block[prev, :, 2 * p + bra, dest, :] = (
                        sign * core[:, 2 * p + 1 - bra, :]
                    )
        cores.append(block.reshape(nl * left, 4, nr * right))
    out.tensors = cores
    return out


def physical_mpo(root, cap=64, window=16, local_tol=1e-13):
    """Return paired physical MPO and absolute signed-root error allowance.

    The implicit positive root stays intact. The approximate export may have a
    small antihermitian part or negative eigenvalues at restricted bond.
    """
    if cap < 1 or window < 1 or local_tol < 0 or not np.isfinite(local_tol):
        raise ValueError("positive cap/window and nonnegative local tolerance required")
    n = len(root.empty)
    bits, gates, sign, gaussian_error = _extract(
        root.slater_orbitals(), window, local_tol
    )
    train = tn.MPS(n, max_bond=cap)
    train.tensors = [
        np.eye(4)[2 * p + h].reshape(1, 4, 1) for p, h in zip(bits[::2], bits[1::2])
    ]
    train.tensors[0] = sign * train.tensors[0]
    work = 1
    for j, rot in reversed(gates):
        gate = np.eye(4)
        gate[np.ix_([2, 1], [2, 1])] = rot
        if j % 2 == 0:
            train.apply_gate(j // 2, 1, gate)
        else:
            train.apply_gate(j // 2, 2, np.kron(np.kron(np.eye(2), gate), np.eye(2)))
        work = max(work, train.tensors[j // 2].shape[-1])
    gate_allowance = float(np.sqrt(np.asarray(train.discarded_weights)).sum())
    signed = _spin_basis(train)
    result, audit = tn.compress(signed, cap, tolerance=1e-14)
    return result, dict(
        gaussian_error=gaussian_error,
        gate_discard=gate_allowance,
        final_discard=audit["discarded_bound"],
        gates=len(gates),
        signed_export_upper=gaussian_error + gate_allowance + audit["discarded_bound"],
        max_preconversion_bond=work,
        sign_string_bond=signed.bond_dimension(),
        stored_bond=result.bond_dimension(),
        normalized_input=True,
    )
