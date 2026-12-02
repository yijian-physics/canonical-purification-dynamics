"""Apply the two-site projected anticommutator by sweeping over local insertions.

At the cut inside each bra pair the ket insertion is left of the cut,
straddles it, or is right of the cut. The three contractions add. Completed
ket insertions share a single environment. The unvaried prefix and suffix are
fixed for the lifetime of the Krylov solve.
"""

import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import _open_right
from ..projected import _LEFT
from ..pump_scaling.kernels import _real_operator


def left_tile(prefix, op, core):
    env = np.tensordot(prefix, core, axes=(2, 0))
    tile = np.tensordot(env, op, axes=((1, 2), (0, 2)))
    return tile.transpose(0, 2, 3, 1).reshape(
        4 * prefix.shape[0], op.shape[-1], core.shape[-1]
    )


def right_env(bra, tile):
    return np.tensordot(bra, tile, axes=((1, 2), (2, 3)))


def left_env(bra, tile):
    return (bra.reshape(-1, bra.shape[-1]).T @ tile.reshape(tile.shape[0], -1)).reshape(
        bra.shape[-1], *tile.shape[1:]
    )


def local_product(left, right):
    return left.reshape(left.shape[0], -1) @ right.reshape(-1, 4 * right.shape[-1])


class InsertionAction:
    """Prepare unvaried rails once. Each call accepts the complete tangent vector."""

    def __init__(self, space, x):
        f = space.frame
        if f.width != 2:
            raise ValueError("two-site tangent required")
        self.frame = f
        self.left = [np.ascontiguousarray(a.real) for a in f.left.tensors]
        self.right = [np.ascontiguousarray(a.real) for a in f.right.tensors]
        self.q = [np.ascontiguousarray(q.real) for q in f.complements]
        self.ops = _real_operator(
            [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
        )
        sites = f.n
        self.head = [None] * sites
        self.tail = [None] * (sites + 1)
        self.left_fixed = [None] * sites
        self.right_fixed = [None] * sites
        self.head[0] = self.tail[sites] = np.ones((1, 1, 1))
        for j in range(sites - 2):
            tile = left_tile(self.head[j], self.ops[j], self.left[j])
            self.left_fixed[j] = tile
            self.head[j + 1] = left_env(self.left[j], tile)
        for j in range(sites - 1, 1, -1):
            tile = _open_right(self.ops[j], self.right[j], self.tail[j + 1])
            self.right_fixed[j] = tile
            self.tail[j] = right_env(self.right[j], tile)
        # Split Q Z as Q times Z or (Q Z) times identity. Only one side varies.
        self.first = [None] * (sites - 1)
        self.second = [None] * (sites - 1)
        self.open_left = [None] * (sites - 1)
        self.open_right = [None] * (sites - 1)
        self.closed_left = [None] * (sites - 1)
        self.closed_right = [None] * (sites - 1)
        for j, (a, b) in enumerate(f.shapes):
            if not a:
                continue
            if a <= b:
                self.first[j] = self.q[j].reshape(f.ranks[j], 4, a)
                tile = left_tile(self.head[j], self.ops[j], self.first[j])
                self.open_left[j] = tile
                self.closed_left[j] = left_env(self.left[j], tile)
            else:
                self.second[j] = np.eye(b).reshape(b, 4, f.ranks[j + 2])
                tile = _open_right(self.ops[j + 1], self.second[j], self.tail[j + 2])
                self.open_right[j] = tile
                self.closed_right[j] = right_env(self.right[j + 1], tile)

    def __call__(self, v):
        f = self.frame
        result = np.zeros_like(v)
        prefix_terms = [None] * (f.n - 1)
        # Descending sweep: insertions at this pair and strictly to its right.
        # The one varying suffix tile is consumed as soon as it is formed.
        following = None
        for j in reversed(range(f.n - 1)):
            shape = f.shapes[j]
            region = slice(f.offsets[j], f.offsets[j + 1])
            current = None
            if shape[0]:
                z = v[region].reshape(shape)
                if self.first[j] is None:
                    first = (self.q[j] @ z).reshape(f.ranks[j], 4, shape[1])
                    lhs = left_tile(self.head[j], self.ops[j], first)
                    rhs = self.open_right[j]
                    mid_right = self.closed_right[j]
                    prefix_terms[j] = (left_env(self.left[j], lhs), self.second[j])
                else:
                    first = self.first[j]
                    second = z.reshape(shape[0], 4, f.ranks[j + 2])
                    lhs = self.open_left[j]
                    rhs = _open_right(self.ops[j + 1], second, self.tail[j + 2])
                    mid_right = right_env(self.right[j + 1], rhs)
                    prefix_terms[j] = (self.closed_left[j], second)
                local = local_product(lhs, rhs)
                if following is not None:
                    local += local_product(self.left_fixed[j], following)
                result[region] = (self.q[j].T @ local).ravel()
                if j:
                    current = _open_right(self.ops[j], first, mid_right)
            if following is not None and j:
                suffix = right_env(self.right[j + 1], following)
                extra = _open_right(self.ops[j], self.left[j], suffix)
                current = extra if current is None else current + extra
            following = current

        # Ascending sweep: insertions starting strictly before the bra pair.
        past = None
        for j in range(1, f.n - 1):
            tile = None
            if prefix_terms[j - 1] is not None:
                mid, second = prefix_terms[j - 1]
                tile = left_tile(mid, self.ops[j], second)
            if past is not None:
                extra = left_tile(past, self.ops[j], self.right[j])
                tile = extra if tile is None else tile + extra
            if tile is not None:
                if f.shapes[j][0]:
                    local = local_product(tile, self.right_fixed[j + 1])
                    result[f.offsets[j] : f.offsets[j + 1]] += (
                        self.q[j].T @ local
                    ).ravel()
                if j < f.n - 2:
                    past = left_env(self.left[j], tile)
        return 2 * result
