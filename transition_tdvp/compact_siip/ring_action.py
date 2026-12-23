"""Projected diagonal multiplication in the odd physical sector."""

import numpy as np


def sectors(labels):
    return [np.flatnonzero(labels == p) for p in (0, 1)]


def block(a, left, s, right):
    return np.ascontiguousarray(a[:, s, :][np.ix_(left, right)])


class ChargeAction:
    """Compile exact nonzero charge blocks of B* diag(2 X) B for MINRES.

    A physical word fixes the prefix parity on all three layers of the
    environment. The four local transitions are prepacked once per solve.
    Only entries corresponding to the incoming tangent coordinates change.
    """

    def __init__(self, frame, scaled):
        self.frame = frame
        self.final_charge = int(frame.x.q[-1][0])
        self.tiles = []
        self.updates = []
        self.outputs = []
        tangent = frame.decode(np.zeros(frame.dimension))
        q_tangent = [sectors(q) for q in tangent.q]
        q_root = [sectors(q) for q in scaled.q]
        q_right = [sectors(q[a]) for q, (_, _, a) in zip(frame.q, frame.cuts)]
        q_mid = [sectors(q) for q in frame.mid]
        for j, (w, y) in enumerate(zip(scaled.a, tangent.a)):
            inputs = np.full(y.shape, -1)
            if j:
                labels = np.full(frame.shapes[j - 1], -1)
                labels.ravel()[frame.indices[j - 1]] = np.arange(
                    *frame.offsets[j - 1 : j + 1]
                )
                inputs[frame.cuts[j][1], :, frame.cuts[j + 1][2]] = labels
                self.outputs.append(
                    [
                        [
                            block(labels, q_mid[j - 1][p], s, q_right[j + 1][p ^ s])
                            for s in (0, 1)
                        ]
                        for p in (0, 1)
                    ]
                )
            tiles = {}
            for p in (0, 1):
                for s in (0, 1):
                    dest = p ^ s
                    yblock = block(y, q_tangent[j][p], s, q_tangent[j + 1][dest])
                    indices = block(inputs, q_tangent[j][p], s, q_tangent[j + 1][dest])
                    variable = np.flatnonzero(indices >= 0)
                    if variable.size:
                        self.updates.append(
                            (yblock, variable, indices.ravel()[variable])
                        )
                    weights = block(w, q_root[j][p], s, q_root[j + 1][dest])
                    left = variation = right = None
                    if j < frame.x.n - 1:
                        a = frame.x.a[j]
                        left = block(a, q_root[j][p], s, q_root[j + 1][dest]).T.copy()
                        q = frame.Q[j].reshape(len(a), 2, -1)
                        variation = block(q, q_root[j][p], s, q_mid[j][dest]).T.copy()
                    if j >= 2:
                        right = block(
                            frame.right[j], q_right[j][p], s, q_right[j + 1][dest]
                        )
                    tiles[p, s] = weights, yblock, left, variation, right
            self.tiles.append(tiles)

    def __call__(self, v):
        for core, flat, indices in self.updates:
            core.ravel()[flat] = v[indices]
        # Select the physical parity of the state at its right boundary.
        right = [np.zeros((0, 0, 0)), np.zeros((0, 0, 0))]
        right[self.final_charge] = np.ones((1, 1, 1))
        tails = [None] * (len(self.tiles) - 1)
        for j in reversed(range(1, len(self.tiles))):
            parts = {}
            next_right = [0, 0]
            for (p, s), (w, y, _, _, bra) in self.tiles[j].items():
                tile = w @ (right[p ^ s] @ y.T)
                a, b, c = tile.shape
                parts[p, s] = tile.transpose(1, 2, 0).reshape(b * c, a)
                if j >= 2:
                    next_right[p] += (bra @ tile.reshape(a, b * c)).reshape(
                        len(bra), b, c
                    )
            right = next_right
            tails[j - 1] = parts
        left = [np.ones((1, 1, 1)), np.zeros((0, 0, 0))]
        out = np.empty_like(v)
        for j, parts in enumerate(tails):
            projected = [0, 0]
            next_left = [0, 0]
            for (p, s), (w, y, bra, q, _) in self.tiles[j].items():
                d = p ^ s
                tile = w.T @ (left[p] @ y)
                a, b, c = tile.shape
                flat = tile.reshape(a, b * c)
                projected[d] += q @ flat
                if j < len(tails) - 1:
                    next_left[d] += (bra @ flat).reshape(len(bra), b, c)
            for (p, s), tile in parts.items():
                out[self.outputs[j][p][s]] = projected[p] @ tile
            left = next_left
        return 2 * out
