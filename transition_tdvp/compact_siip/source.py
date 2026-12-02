"""Project L(X²) with two root cores separately through each physical cut."""

import numpy as np
from ..projected import _COORDS


class FactorizedSource:
    """Physical row-major Liouvillian MPO with exact projected two-root source."""

    def __init__(self, cores):
        bank = []
        left = 1
        for w in cores:
            w = np.asarray(w)
            if w.ndim != 4 or w.shape[:3] != (left, 4, 4) or not np.isfinite(w).all():
                raise ValueError("invalid qubit Liouvillian MPO")
            bank.append(np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True))
            left = w.shape[-1]
        if len(bank) < 2 or left != 1:
            raise ValueError("expected an open qubit chain of length at least two")
        self.cores = tuple(bank)

    @classmethod
    def from_rails(cls, rails):
        """Consume GeneratorSource.rails, already fused with left multiplication."""
        out = cls.__new__(cls)
        # The input 00+11 to the first root makes local multiplication the identity.
        bank = []
        left = 1
        for w in rails:
            w = np.asarray(w)
            if (
                w.ndim != 5
                or w.shape[:4] != (left, 4, 4, 4)
                or not np.isfinite(w).all()
            ):
                raise ValueError("invalid compiled Liouvillian rail")
            bank.append(w[:, :, :, 0, :] + w[:, :, :, 3, :])
            left = w.shape[-1]
        if len(bank) < 2 or left != 1:
            raise ValueError("expected compiled open chain of length at least two")
        out.cores = tuple(bank)
        return out

    def __call__(self, x, space):
        if x.n != len(self.cores):
            raise ValueError("generator and root lengths differ")
        return project_rails(x, space, self.cores)


def squared_tile(prefix, a, w):
    """Return (frame, output, generator, root1, root2) at the outgoing cut."""
    b = a.reshape(a.shape[0], 2, 2, a.shape[-1])
    temp = np.tensordot(prefix, b, axes=((3,), (0,)))  # frame gen root1 k j new2
    pair = np.tensordot(temp, b, axes=((2, 3), (0, 2)))  # frame gen j new2 i new1
    out = np.tensordot(
        pair, w.reshape(w.shape[0], 4, 2, 2, w.shape[-1]), axes=((1, 4, 2), (0, 2, 3))
    )
    return out.transpose(0, 3, 4, 2, 1)


def project_rails(x, space, w):
    """Project a Liouvillian with Pauli output and row-major matrix input."""
    frame = space.frame
    if frame.width != 2:
        raise ValueError("two-site Hermitian tangent frame required")
    suffix = np.ones((1, 1, 1, 1))
    right = [None] * (x.n - 1)
    for j in reversed(range(1, x.n)):
        a = x.tensors[j].transpose(2, 1, 0)
        tile = squared_tile(suffix, a, w[j].transpose(3, 1, 2, 0))
        right[j - 1] = tile.transpose(2, 3, 4, 1, 0).reshape(-1, 4 * tile.shape[0])
        if j >= 2:
            suffix = np.tensordot(
                frame.right.tensors[j].conj(), tile, axes=((1, 2), (1, 0))
            )
    prefix = np.ones((1, 1, 1, 1))
    coords = np.empty(frame.dimension, complex)
    for j, (basis, rhs) in enumerate(zip(frame.complements, right)):
        tile = squared_tile(prefix, x.tensors[j], w[j])
        left = tile.reshape(4 * prefix.shape[0], -1)
        coords[frame.offsets[j] : frame.offsets[j + 1]] = (
            basis.conj().T @ (left @ rhs)
        ).ravel()
        if j < x.n - 2:
            prev = frame.left.tensors[j].reshape(left.shape[0], -1)
            prefix = (prev.conj().T @ left).reshape(prev.shape[1], *tile.shape[2:])
    return space.restrict(coords)
