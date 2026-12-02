"""Reuse a real tangent insertion train throughout one projected Sylvester solve."""

import numpy as np
from ..projected import _LEFT
from ..pump_scaling.kernels import _encode_real, _real_operator, _round_pauli


class RealAction:
    """The fixed rails of Bv never change within a Krylov solve."""

    def __init__(self, space, x):
        f = space.frame
        self.frame = f
        self.ops = _real_operator(
            [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
        )
        self.train = f.decode(np.zeros(space.dimension))
        self.train.tensors = [np.ascontiguousarray(a.real) for a in self.train.tensors]
        self.blocks = []
        for j, (a, b) in enumerate(f.shapes):
            if a == 0:
                continue
            if a <= b:
                view = self.train.tensors[j + 1][
                    f._cuts[j + 1][1], :, f._cuts[j + 2][2]
                ]
                basis = None
            else:
                view = self.train.tensors[j][f._cuts[j][0], :, f._cuts[j + 1][1]]
                basis = f.complements[j].real
            self.blocks.append(
                (slice(f.offsets[j], f.offsets[j + 1]), (a, b), basis, view)
            )

    def fill(self, v):
        for region, shape, basis, view in self.blocks:
            block = v[region].reshape(shape)
            if basis is not None:
                block = basis @ block
            view[...] = block.reshape(view.shape)

    def __call__(self, v):
        self.fill(v)
        return 2 * _encode_real(self.frame, self.ops, self.train)

    def finish(self, v, cap):
        # _round_pauli consumes this train. MINRES has finished using the workspace.
        self.fill(v)
        f, _, cut = _round_pauli(self.train, cap, False)
        return f, cut
