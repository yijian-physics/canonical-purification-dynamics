"""Small-chain online sign/defect checks using only two stored numerical roots."""

from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from scalable_cp_witness import fit_witness
from ..coherent_long_time import tdvp
from ..root_only_certified.certificate import CertificateState, native_witness
from ..root_only_certified.local_telescope import trace_norm
from ..vacuum_spatial_tdvp.spin import energy


def segment(x0, x1, h, previous, factor, policy, refresh):
    if x0.n > 8:
        raise ValueError("dense sign and local-channel ledger limited to eight spins")
    if policy not in ("active", "lazy", "none"):
        raise ValueError("invalid witness policy")
    start = perf_counter()
    a, b = matrix(x0), matrix(x1)
    channel = np.exp(-h * energy(x0.n)) * (a @ a)
    density = trace_norm(b @ b - channel)
    lam, u = np.linalg.eigh((channel + channel.conj().T) / 2)
    q = (u * np.sqrt(np.maximum(lam, 0))) @ u.conj().T
    lam, u = np.linalg.eigh((b + b.conj().T) / 2)
    negative = float(np.linalg.norm(np.minimum(lam, 0)))
    abs_b = (u * np.abs(lam)) @ u.conj().T
    local = float(np.linalg.norm(abs_b - q))
    gap = float(lam[0])
    wstart = perf_counter()
    fit = 0
    discrep = None
    full = 4 ** (x0.n // 2)
    if policy != "none":
        if factor is None:
            # A finite-chain event-local seed built solely from the numerical opened root.
            factor = matrix_to_mpo(
                (u * np.sqrt(np.maximum(lam, 0))) @ u.conj().T, x0.n, min(8, full)
            )
            fit = 1
        elif policy == "active" or refresh:
            factor, _ = fit_witness(
                factor,
                x1,
                tdvp.identity(x0.n),
                min(8, full),
                min(16, full),
                iterations=2,
            )
            fit = 1
        discrep = float(native_witness(x1, factor, work=min(32, full)))
    wt = perf_counter() - wstart if policy != "none" else 0.0
    loss, telescope = previous
    cert = CertificateState(density=loss).propose(
        h, density, negative=negative, witness=discrep, root_lower=gap
    )
    total = telescope + local
    upper = min(cert.cp_bound, total + 2 * negative)
    return (
        (cert.density, total),
        factor,
        dict(
            upper=upper,
            density_ledger=cert.density,
            local_density=density,
            channel_root_increment=local,
            channel_root_sum=total,
            negative=negative,
            gap=gap,
            witness_gap=discrep,
            witness_fits=fit,
            witness_bond=0 if factor is None else factor.bond_dimension(),
            witness_seconds=wt,
            certificate_seconds=perf_counter() - start,
        ),
    )
