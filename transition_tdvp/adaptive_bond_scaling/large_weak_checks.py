"""Direct active-root × dimer check of N=13 physical windows, one sector at a time."""

import json

import numpy as np

from .design import DATA
from .large_weak import _psi, active, outer3, overhang, seam
from .windows import addresses, residual


def projected(x, psi, i, j):
    # An even 13-bit word index stores physical bits 0..11, bit 12 implicit.
    # Recover the exterior dimer (b10,b11) from the last two physical bits.
    def locate(ix):
        g = ix.ravel()
        last = np.array([bin(a).count("1") % 2 for a in g])
        return g >> 2, (g & 1) ^ last, last

    row, u, v = locate(i)
    col, r, s = locate(j)
    d = x[np.ix_(row, col)]
    d *= psi[2 * u[:, None] + r, 2 * v[:, None] + s]
    dw, de = i.shape
    return d.reshape(dw, de, dw, de).transpose(0, 2, 1, 3).reshape(dw * dw, de * de)


def check(j, l, w, expected):
    e = 24 + 1 + j // 2
    a, b = [active(min(i, 29)) for i in (e - 1, e)]
    x = _psi(4)
    y = x if j < 10 else _psi(5)
    h = addresses(13, l, w)
    z = 0.0
    for i in h:
        for k in h:
            z += residual(projected(a, x, i, k), projected(b, y, i, k))[0]
    gap = abs(float(np.sqrt(z)) - expected)
    assert gap < 1e-9
    print(j, l, w, gap, flush=True)
    return {
        "n": 13,
        "layer": 5,
        "j": j,
        "left": l,
        "width": w,
        "direct": float(np.sqrt(z)),
        "transfer": expected,
        "gap": gap,
    }


if __name__ == "__main__":
    checks = [
        check(8, 8, 3, seam(5, 8, 8)),
        check(8, 8, 4, overhang(5)),
        check(10, 10, 3, outer3(5, True, True)),
        check(4, 3, 8, seam(5, 4, 3)),
    ]
    (DATA / "large_weak_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
