"""Fit and apply one doubled-site unitary from a finite physical channel."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from factor_tdvp.tangent_solver import tn

# Historical standalone drivers also use "local_cp_large" as a module name.
# Load just the original arithmetic without claiming that name in sys.modules.
_spec = spec_from_file_location(
    "_native_procrustes",
    Path(__file__).resolve().parents[2] / "local_cp_large" / "procrustes.py",
)
_native = module_from_spec(_spec)
_spec.loader.exec_module(_native)
CompactGate = _native.CompactGate
fit_unfolded = _native.fit_unfolded
apply_compact = _native.apply_compact


def geometry(n, term_start, support, active_width, fit_width):
    """Center nested open-chain windows on the elementary channel support."""
    if (
        not 0 <= term_start <= n - support
        or not 1 <= support <= active_width <= fit_width
    ):
        raise ValueError(
            "expected a supported channel inside nested active and fitting windows"
        )
    active_width, fit_width = min(active_width, n), min(fit_width, n)

    def start(width):
        return min(max(0, term_start - (width - support) // 2), n - width)

    return start(active_width), active_width, start(fit_width), fit_width


def physical_marginal(state, start, width):
    """Trace the exterior physical sites and all ancillas of the current amplitude."""
    if not 1 <= width <= state.n or not 0 <= start <= state.n - width:
        raise ValueError("invalid fitting region")
    state.move_center(start)
    block = state.tensors[start]
    for core in state.tensors[start + 1 : start + width]:
        block = np.tensordot(block, core, axes=(-1, 0))
    # Both exterior MPS bases are orthonormal with the center inside the block.
    block = block.reshape(block.shape[0], *([2] * (2 * width)), block.shape[-1])
    rows = np.moveaxis(block, tuple(range(1, 2 * width, 2)), tuple(range(width)))
    rows = rows.reshape(2**width, -1)
    return rows @ rows.conj().T


def fit(before, after, offset, width):
    """Apply the repository's regularized Procrustes prescription to two marginals."""
    before, after = np.asarray(before), np.asarray(after)
    if before.ndim != 2 or not before.shape[0]:
        raise ValueError("expected a nonempty square marginal")
    n = before.shape[0].bit_length() - 1
    if (
        before.shape != (2**n, 2**n)
        or after.shape != before.shape
        or not 0 <= offset <= n - width
        or width < 1
    ):
        raise ValueError("invalid marginal or active window")

    def unfold(rho):
        values, vectors = np.linalg.eigh((rho + rho.conj().T) / 2)
        root = (
            vectors * np.sqrt(np.where(values > 2e-15 * values[-1], values, 0))
        ) @ vectors.conj().T
        pieces = tn.to_interleaved(root, n).reshape(4**offset, 4**width, -1)
        return pieces.transpose(1, 0, 2).reshape(4**width, -1)

    return fit_unfolded(unfold(before), unfold(after))


def apply(state, start, width, gate, cap):
    """Apply the fitted gate and normalize after its native spatial SVD split."""
    if cap < 1:
        raise ValueError("positive spatial bond required")
    state.max_bond = cap
    return float(sum(apply_compact(state, start, width, gate)))


def update(
    state, term_start, support, channel, active_width, fit_width, cap, *, before=None
):
    """Fit using the incoming physical marginal or a supplied physical region cache."""
    left, width, region, size = geometry(
        state.n, term_start, support, active_width, fit_width
    )
    rho = physical_marginal(state, region, size) if before is None else before
    if rho.shape != (2**size, 2**size):
        raise ValueError("physical marginal does not match the fitting window")
    gate = fit(rho, channel(rho, region), left - region, width)
    cut = apply(state, left, width, gate, cap)
    return dict(
        fit_residual=gate.residual, discarded=cut, bond=state.bond_dimension(), gates=1
    )
