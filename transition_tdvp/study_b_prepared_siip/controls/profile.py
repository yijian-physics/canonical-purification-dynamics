"""Independent 1% relative Schmidt ranks of the control responses."""

import json

import numpy as np

from ...adaptive_spatial_siip.bridge import _target
from . import bank as b


def velocity(rho, drho, z):
    """Final velocity in the numerical support, with residual in the whole density."""
    eig, u = np.linalg.eigh(rho)
    root = np.sqrt(np.maximum(0, eig))
    den = root[:, None] + root[None, :]
    rhs = u.conj().T @ drho @ u
    d = u @ np.divide(rhs, den, out=np.zeros_like(rhs), where=den > root.max() * 1e-7) @ u.conj().T
    residual = b.norm(z @ d + d @ z - drho) / b.norm(drho)
    return d, residual


def profile(y):
    rank, _, entropy = b.joins.complexity(y)
    return dict(rank=int(rank), entropy=entropy, norm=np.sqrt(b.chain_overlap(y, y).real))


def measure(key, mode, h, seed, depth):
    start, cpu = b.now(), b.process_time()
    _, x, a, q, row = b.compile_one(mode, h, seed, depth)
    p = b.PROB
    if row["half"]:
        base = b.amplitude(x, h)[0]
        initial = base * 2
        target = _target(base, b.EXPOSURE)
        update = [c.copy() for c in target]
        update[h - 1][:, :, :1] -= base[-1]
        change = [c.copy() for c in target]
        change[h - 1][:, :, :1] *= -(1 - 2 * p) / (2 * (1 - p))
        change[h - 1][:, :, 1:] *= (1 - 2 * p) / (2 * p)
        residual = None
    else:
        image = b.flip(a, 3 << 3)
        rho = (1 - p) * a + p * image
        z = b.ref.root(rho)
        d, residual = velocity(rho, (1 - 2 * p) * (image - a), z)

        def train(x):
            t = b.amplitude(x, h)[0]
            return t if q is None else b.embed(t, q)[0]

        initial, target, update, change = map(train, [x, z, z - x, d])
    result = dict(
        key=key,
        initial=profile(initial),
        target=profile(target),
        update=profile(update),
        final_velocity=profile(change),
        residual=residual,
    )
    return dict(**result, wall=b.now() - start, cpu=b.process_time() - cpu, rss=b.rss())


if __name__ == "__main__":
    b.initialize()
    out = b.HERE / "profiles.json"
    data = {s[0]: measure(*s) for s in b.names()}
    if out.exists():
        old = json.loads(out.read_text())
        for key, row in data.items():
            for k in ("initial", "target", "update", "final_velocity"):
                assert row[k]["rank"] == old[key][k]["rank"]
                assert abs(row[k]["norm"] - old[key][k]["norm"]) < 1e-7
    else:
        b.write(out, data)
    print("independent ranks", len(data), max(row["residual"] or 0.0 for row in data.values()))
