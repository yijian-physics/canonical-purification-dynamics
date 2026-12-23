"""Prepare a pump root at a chosen time by adding sites from right to left.

Each gate acts on a contiguous interval of paired physical and reference sites.
In the Slater frame the rows are particles followed by holes. A particle-hole
rotation has Jordan-Wigner strings on the two copies to its left. At the moment
we add a site, every site strictly to the left of the gate is still vacuum on
both copies, so all omitted prefixes have eigenvalue +1.
"""

import numpy as np
from scipy.fft import dct


def _rotation(k, gamma, t):
    """Canonical particle-hole rotation for an isolated open k-site chain."""
    # The staggered cosine modes diagonalize the signless path Laplacian
    # (degree on the diagonal and +1 on each nearest-neighbor bond).
    angles = np.pi * np.arange(k) / k
    modes = dct(np.eye(k), type=2, norm="ortho")
    modes[1::2] *= -1
    # The zero mode has rate exactly gamma even at a rank opening.
    exposure = t * (gamma + 4 * np.sin(0.5 * angles) ** 2)
    c = np.eye(k) + (modes * np.expm1(-0.5 * exposure)) @ modes.T
    s = (modes * np.sqrt(-np.expm1(-exposure))) @ modes.T
    return np.block([[c, s], [-s, c]])


def gate(k, gamma, t):
    """Return U_k times the inverse of U_{k-1} on the rightmost k-1 sites."""
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("gate width must be a positive integer")
    if not np.isfinite([gamma, t]).all() or min(gamma, t) < 0:
        raise ValueError("onsite gain and time must be finite and nonnegative")
    turn = _rotation(k, gamma, t)
    if k > 1:
        right = np.r_[1:k, k + 1 : 2 * k]
        turn[:, right] = turn[:, right] @ _rotation(k - 1, gamma, t).T
    return turn


def prepare(n, gamma, t, window):
    """Return the 2n by n oriented frame prepared from vacuum, independently at t.

    At full width successive rotations telescope. For a shorter window we reuse
    the last gate as the left edge moves, leaving the far right sites untouched.
    Only open chains of at most `window` sites enter the gate construction.
    """
    if not all(isinstance(v, (int, np.integer)) and v > 0 for v in (n, window)):
        raise ValueError("chain length and window must be positive integers")
    frame = np.vstack((np.zeros((n, n)), np.eye(n)))
    for i in range(n - 1, -1, -1):
        k = min(window, n - i)
        if n - i <= window:
            turn = gate(k, gamma, t)
        # Columns before i still describe uncoupled vacuum sites.
        particles = frame[i : i + k, i:]
        holes = frame[n + i : n + i + k, i:]
        block = turn @ np.vstack((particles, holes))
        particles[:] = block[:k]
        holes[:] = block[k:]
    return frame
