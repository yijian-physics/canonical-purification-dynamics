"""Identity-regularized local Procrustes fit and doubled-site MPS gate application."""

from dataclasses import dataclass
import numpy as np


def normalize_center(state):
    norm = float(np.linalg.norm(state.tensors[state.center]))
    state.tensors[state.center] /= norm
    return norm


@dataclass
class CompactGate:
    basis: np.ndarray
    rotation: np.ndarray
    residual: float

    def act(self, block):
        left, physical, right = block.shape
        flat = block.transpose(1, 0, 2).reshape(physical, -1)
        coordinates = self.basis.conj().T @ flat
        flat = flat + self.basis @ (self.rotation @ coordinates - coordinates)
        return flat.reshape(physical, left, right).transpose(1, 0, 2)


def fit_unfolded(initial, desired):
    """Fit a unitary acting on the row index, extended by identity off the data span."""
    basis, values, _ = np.linalg.svd(
        np.column_stack([initial, desired]), full_matrices=False
    )
    basis = basis[:, values > 1e-13 * values[0]]
    a, b = basis.conj().T @ initial, basis.conj().T @ desired
    u, _, vh = np.linalg.svd(
        b @ a.conj().T + 1e-12 * np.eye(len(a)), full_matrices=False
    )
    rotation = u @ vh
    residual = np.linalg.norm(initial + basis @ (rotation @ a - a) - desired)
    return CompactGate(basis, rotation, float(residual))


def apply_compact(state, start, width, gate):
    state.move_center(start)
    block = state.tensors[start]
    for tensor in state.tensors[start + 1 : start + width]:
        block = np.tensordot(block, tensor, axes=(-1, 0))
    left, right = block.shape[0], block.shape[-1]
    block = gate.act(block.reshape(left, 4**width, right))
    discarded = []
    for offset in range(width - 1):
        split_matrix = block.reshape(left * 4, -1)
        try:
            u, s, vh = np.linalg.svd(split_matrix, full_matrices=False)
        except np.linalg.LinAlgError:
            if not np.isfinite(split_matrix).all():
                raise
            from scipy.linalg import svd

            u, s, vh = svd(split_matrix, full_matrices=False, lapack_driver="gesvd")
        rank = min(state.max_bond, max(1, int(np.sum(s > 1e-13 * s[0]))))
        discarded.append(float(np.sum(s[rank:] ** 2)))
        state.tensors[start + offset] = u[:, :rank].reshape(left, 4, rank)
        block = s[:rank, None] * vh[:rank]
        left = rank
    state.tensors[start + width - 1] = block.reshape(left, 4, right)
    state.center = start + width - 1
    normalize_center(state)
    return discarded
