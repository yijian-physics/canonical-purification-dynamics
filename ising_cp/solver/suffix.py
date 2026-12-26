"""Right environments for a left-to-right sweep, optionally checkpointed."""

import os


class Suffix:
    """Access cuts in nondecreasing order. Each cut excludes the active window.

    The callback absorbs site k into the environment for k+1. Only the prefix
    before the requested cut has changed, so replay uses untouched tensors.
    Repeated cuts occur at the boundaries of a forward pass.
    """

    def __init__(self, n, first, edge, absorb):
        self.n = n
        self.absorb = absorb
        self.stride = 16 if os.getenv("LOWMEM") == "1" else 1
        self.keep = {n: edge}
        self.last = first
        state = edge
        for k in range(n - 1, first - 1, -1):
            state = absorb(k, state)
            if k % self.stride == 0 or k == first:
                self.keep[k] = state

    def __getitem__(self, cut):
        if not self.last <= cut <= self.n:
            raise ValueError("Right environments require nondecreasing cuts")
        for k in range(self.last, cut):
            self.keep.pop(k, None)
        self.last = cut
        if cut not in self.keep:
            high = min(self.n, cut + self.stride - cut % self.stride)
            for k in range(high - 1, cut - 1, -1):
                self.keep[k] = self.absorb(k, self.keep[k + 1])
        return self.keep[cut]
