"""Conditional real rotations for one parity-preserving SWSSB clock."""

from functools import lru_cache
import numpy as np

from ..swssb_tables import ABSORB, SCRAMBLE


@lru_cache(maxsize=128)
def event(alpha, h):
    from scipy.linalg import expm

    if not 0 <= alpha <= 1 or h < 0 or not np.isfinite(h):
        raise ValueError("expected a physical rate and finite nonnegative time")
    return expm(
        h * ((1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE - np.eye(8))
    )


@lru_cache(maxsize=128)
def uniformized_event(alpha, h):
    """Poisson sum of the stochastic event matrix, in NumPy only."""
    if not 0 <= alpha <= 1 or h < 0 or not np.isfinite(h):
        raise ValueError("expected a physical rate and finite nonnegative time")
    squarings = max(0, int(np.frexp(h)[1]))
    t = np.ldexp(h, -squarings)
    event_matrix = (1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE
    mass = np.exp(-t)
    power = np.eye(8)
    channel = mass * power
    # Retain paths to rare newly occupied states even at very short times.
    k = 0
    while k < 8 or mass > 1e-18:
        k += 1
        mass *= t / k
        power = event_matrix @ power
        channel += mass * power
    for _ in range(squarings):
        channel = channel @ channel
        channel /= channel.sum(axis=0)
    return channel


def widths(buffer):
    if isinstance(buffer, (int, np.integer)):
        buffer = (buffer, buffer)
    if len(buffer) != 2 or any(
        not isinstance(x, (int, np.integer)) or x < 0 for x in buffer
    ):
        raise ValueError("buffer must give nonnegative left and right widths")
    return tuple(buffer)


PARITY = np.array([0, 1, 1, 0, 1, 0, 0, 1])


def rotations(probability, channel, left, right):
    """Return [buffer word, output triple, input triple] proper orthogonal blocks.

    Within each support parity, the unique shortest plane rotation between the
    two nonnegative unit vectors fixes their common orthogonal complement.
    Unoccupied buffer/parity sectors get identity. Buffers use left then right
    site order. The input marginal has sites ordered left, support, right.
    """
    left, right = widths((left, right))
    p = np.asarray(probability, dtype=float)
    table = p.reshape(1 << left, 8, 1 << right).transpose(0, 2, 1).reshape(-1, 8)
    ch = np.asarray(channel)
    if ch.shape != (8, 8) or not np.isfinite(table).all() or np.any(table < 0):
        raise ValueError("invalid triple channel or buffer marginal")
    if np.any(np.abs(ch[PARITY[:, None] != PARITY[None, :]]) > 1e-13):
        raise ValueError("channel mixes support parities")
    target = np.maximum(table @ ch.T, 0.0)
    result = np.tile(np.eye(8), (len(table), 1, 1))
    for parity in (0, 1):
        ids = np.flatnonzero(PARITY == parity)
        a = np.sqrt(table[:, ids])
        b = np.sqrt(target[:, ids])
        an = np.linalg.norm(a, axis=1)
        bn = np.linalg.norm(b, axis=1)
        a /= np.where(an > 0, an, 1)[:, None]
        b /= np.where(bn > 0, bn, 1)[:, None]
        # K = b a^T - a b^T, O = I + K + K^2 / (1 + a.b).
        # For positive vectors, a.b >= 0 even at rank opening.
        k = b[:, :, None] * a[:, None, :] - a[:, :, None] * b[:, None, :]
        cosine = np.einsum("bi,bi->b", a, b)
        result[:, ids[:, None], ids] += k + k @ k / (1 + cosine)[:, None, None]
    return result


def apply_rotations(block, rotation, left, right):
    """Apply the controlled rotation to (left bond, physical window, right bond)."""
    dl, _, dr = block.shape
    nl, nr = 1 << left, 1 << right
    v = block.reshape(dl, nl, 8, nr, dr).transpose(1, 3, 2, 0, 4)
    out = rotation @ v.reshape(nl * nr, 8, dl * dr)
    return out.reshape(nl, nr, 8, dl, dr).transpose(3, 0, 2, 1, 4).reshape(block.shape)
