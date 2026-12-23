"""Lift each split physical gain channel using bounded Gaussian marginals."""

import numpy as np

from .pump import WindowCaches, schedule
from .core import geometry


def _pair(holes):
    """Positive square roots of the local hole and particle covariances."""
    values, modes = np.linalg.eigh((holes + holes.T) * 0.5)
    if values[0] < -1e-10 or values[-1] > 1 + 1e-10:
        raise ArithmeticError("nonphysical hole covariance")
    values = np.clip(values, 0, 1)
    return (modes * np.sqrt(values)) @ modes.T, (modes * np.sqrt(1 - values)) @ modes.T


class ChannelLift:
    """Incremental circuit with an independent open gain cache per window.

    Each local orthogonal maps the prechannel canonical Slater frame to the
    postchannel frame in the same orientation. The rotation also specifies
    what happens to components outside the span of the incoming local root.
    """

    def __init__(self, n, gamma, width, padding, order="sites-first"):
        if not all(isinstance(v, (int, np.integer)) for v in (n, width, padding)):
            raise ValueError("integer size, window and padding required")
        if not 2 <= width <= n or padding < 0:
            raise ValueError("invalid channel window")
        self.n, self.width = n, width
        self.events = schedule(n, gamma, order)
        self.cache = WindowCaches(n, self.events, width, width, padding)
        self.blocks = {}
        for jump, _ in self.events:
            start = geometry(n, jump.start, jump.width, width, width)[0]
            lo, q = self.cache.regions[start, width]
            rows = slice(start - lo, start - lo + width)
            # Keep a view: WindowCaches updates these arrays in place.
            self.blocks[jump] = (start, q[rows, rows])

    def advance(self, frame, h):
        if not np.isfinite(h) or h <= 0:
            raise ValueError("positive finite interval required")
        if frame.shape != (2 * self.n, self.n) or frame.dtype != float:
            raise ValueError("expected a real float64 (2n,n) frame")
        for jump, fraction in self.events:
            start, holes = self.blocks[jump]
            c0, s0 = _pair(holes)
            self.cache.advance(jump, fraction * h)
            c1, s1 = _pair(holes)
            # U(Q_after) U(Q_before)^T, with U(Q) = [[c,s],[-s,c]].
            a, b = c1 @ c0 + s1 @ s0, s1 @ c0 - c1 @ s0
            p = frame[start : start + self.width]
            j = self.n + start
            v = frame[j : j + self.width]
            p[:], v[:] = a @ p + b @ v, a @ v - b @ p
        return len(self.events)
