"""Independent numerical checks of the identity-path allowance and Hermitian gauge."""

import json
from time import perf_counter as tick, process_time as cpu
import numpy as np
from .weighted import vector, group
from .witness import snap, HERE, C
from .driver import check
from ..physical.measure import rss


def replay(z):
    skew = 0.0
    for a in z:
        b = np.einsum("ps,lsr->lpr", C.conj(), a)
        skew = max(skew, np.linalg.norm(b.imag))
    offset = 0.0
    phase = 1.0
    nprod = 1.0
    minimum = 1.0
    for a in vector(group(z, 4)):
        p = a[0, :, :, 0]
        ph = np.trace(p) / abs(np.trace(p))
        b = p / ph
        m = (b + b.conj().T) * 0.5
        minimum = min(minimum, np.linalg.eigvalsh(m)[0])
        u = np.linalg.solve(m, p)
        n = np.linalg.norm(u, 2)
        phase *= ph
        nprod *= n
        offset = offset * n + np.linalg.norm(u - ph * np.eye(len(m)), 2)
    return [skew, abs(nprod - 1) + offset, abs(phase - 1), minimum]


if __name__ == "__main__":
    check()
    a, b = tick(), cpu()
    vals = np.array([replay(snap(i)) for i in range(17, 2887)])
    out = dict(
        secs=tick() - a,
        cpu=cpu() - b,
        rss=rss(),
        count=len(vals),
        gauge=vals[:, 0].max(),
        offset=vals[:, 1].max(),
        phase=vals[:, 2].max(),
        minimum=vals[:, 3].min(),
    )
    print(out)
    assert out["minimum"] > 0 and out["offset"] < 1e-8 and out["gauge"] < 1e-10
    with (HERE / "phase.json").open("x") as f:
        json.dump(out, f, indent=2)
