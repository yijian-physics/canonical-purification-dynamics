"""Hermitian normalized conversion of a truncated spatial pump root."""

import hashlib
import json
import math
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix, mpo, tn
from ..coherent import make_fermion
from .pump_audit import load_mpo, read
from .pump_runs import OUT


def normalized_error_bound(error):
    """Worst signed distance to a unit exact root after real orthogonal projection and normalization."""
    if not math.isfinite(error) or not 0 <= error < 1:
        raise ValueError("a finite signed error below one is required")
    return error * math.sqrt(2 / (1 + math.sqrt((1 - error) * (1 + error))))


def _materialize(raw, adjoint, weight):
    # A real shared coefficient keeps the paired blocks exact adjoints.
    return tn.add(raw, adjoint, alpha=weight, beta=weight)


def normalized_hermitian(raw, signed_upper):
    """Return (Hermitian physical MPO, receipt) using a numerical Frobenius normalization.

    signed_upper covers the input's signed distance to the desired unit root.
    Arithmetic follows the binary64 Schmidt and contraction benchmark. Every
    retained block is kept; the resulting bond is at most twice the raw bond.
    """
    bound = normalized_error_bound(signed_upper)
    adj = mpo.adjoint(raw)
    norm_squared = (tn.overlap(raw, raw).real + tn.overlap(raw, adj).real) / 2
    if not math.isfinite(norm_squared) or norm_squared <= 0:
        raise ArithmeticError("the Hermitian projection has no resolved positive norm")
    norm = math.sqrt(norm_squared)
    weight = 0.5 / norm
    result = _materialize(raw, adj, weight)
    return result, dict(
        raw_signed_upper=signed_upper,
        hermitian_norm_before=norm,
        weight=weight,
        signed_normalized_upper=bound,
        bond=result.bond_dimension(),
        tensor_bytes=sum(a.nbytes for a in result.tensors),
        arithmetic="real-arithmetic signed bound evaluated in binary64",
    )


def load(receipt_path):
    """Reconstruct the stored Hermitian MPO from the raw archive and shared real coefficient."""
    path = Path(receipt_path)
    receipt = json.loads(path.read_text())
    raw_path = path.parent / receipt["raw_archive"]
    if (
        hashlib.sha256(raw_path.read_bytes()).hexdigest()
        != receipt["raw_archive_sha256"]
    ):
        raise ValueError("input archive differs from the normalization receipt")
    state = load_mpo(raw_path)
    return _materialize(state, mpo.adjoint(state), receipt["weight"])


def main():
    directory = OUT.parent / "pump_normalized"
    directory.mkdir(exist_ok=True)
    modes = read("modal")
    spatial = read("schmidt")
    for n, cap in ((8, 32), (32, 128)):
        t = 8.0
        path = OUT / f"n{n}_T8_physical.npz"
        case = next(r for r in spatial if (r["n"], r["t"], r["cap"]) == (n, t, cap))
        modal = next(r for r in modes if (r["n"], r["t"]) == (n, t))
        # The spatial estimate concerns the incoming modal root. Include its path error.
        raw_upper = case["signed_export_upper"] + float(modal["path_upper"])
        raw = load_mpo(path)
        tick = perf_counter()
        result, record = normalized_hermitian(raw, raw_upper)
        seconds = perf_counter() - tick
        observed_norm = tn.norm(result)  # independent right-to-left QR
        record.update(
            n=n,
            t=t,
            raw_bond=cap,
            modal_upper=modal["path_upper"],
            raw_archive="../pump/" + path.name,
            raw_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            normalized_qr_norm=observed_norm,
            seconds=seconds,
        )
        if abs(observed_norm - 1) > 1e-11:
            raise ArithmeticError("independent normalized MPO norm check failed")
        if n == 8:
            dense = matrix(result)
            reference = make_fermion(n).reference_root(t)
            signed = np.linalg.norm(dense - reference)
            record.update(
                dense_signed_error=float(signed),
                dense_hermiticity=float(np.linalg.norm(dense - dense.conj().T)),
                dense_trace_square=float(np.trace(dense @ dense).real),
                dense_negative_frobenius=float(
                    np.linalg.norm(np.minimum(np.linalg.eigvalsh(dense), 0))
                ),
            )
            if signed > record["signed_normalized_upper"] + 1e-12:
                raise ArithmeticError(
                    "small dense comparison exceeds the numerical upper"
                )
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["process_peak_bytes_through_verification"] = (
            rss if sys.platform == "darwin" else 1024 * rss
        )
        out = directory / f"n{n}_T8.json"
        out.write_text(json.dumps(record, indent=2) + "\n")
        print(
            n,
            result.bond_dimension(),
            seconds,
            observed_norm,
            record["signed_normalized_upper"],
            flush=True,
        )


if __name__ == "__main__":
    main()
