"""Exploratory extension. Embed the final qubit in five sites by a direct Haar circuit."""

import argparse
from pathlib import Path
import threading

import numpy as np

from .physics import Frame, HERE, make, haar, tn, sources, solver
from .run import step, tick, save, tt, watchdog, DEPTHS

EXTRA = range(120215, 120220)


def embed(raw, iso):
    """Form a physical 11-site MPO in spatial order with no policy-driven cut."""
    n = len(iso).bit_length() - 1
    edge = raw[-1].reshape(-1, 2, 2)
    tensor = iso @ edge @ iso.conj().T
    block = np.stack([tn.to_interleaved(a, n) for a in tensor])
    parts = []
    x = block
    for i in range(n - 1):
        u, s, v = np.linalg.svd(x.reshape(len(x) * 4, -1), full_matrices=False)
        r = np.sum(s > s[0] * 1e-14)
        parts.append(u[:, :r].reshape(len(x), 4, r))
        x = s[:r, None] * v[:r]
    parts.append(x.reshape(-1, 4, 1))
    back = parts[0]
    for a in parts[1:]:
        back = back.reshape(-1, len(a)) @ a.reshape(len(a), -1)
    return raw[:-1] + parts, np.linalg.norm(back.reshape(block.shape) - block)


class Exterior(Frame):
    """Keep the last five physical sites compressed to a 2-dimensional image for observation."""

    def __init__(self):
        frame = make("uncoupled")
        super().__init__(frame.x)
        self.base = self.x[0]
        self.iso = np.eye(32, dtype=complex)[:, [0, 16]]

    def layer(self, rng, d):
        for i in range(d % 2, 4, 2):
            gate = haar(rng)
            self.iso = np.einsum("ij,ajb->aib", gate, self.iso.reshape(2**i, 4, -1)).reshape(32, 2)

    def export(self):
        self.drift = np.linalg.norm(self.iso.conj().T @ self.iso - np.eye(2))
        assert self.drift < 1e-12
        self.q, r = np.linalg.qr(self.iso)
        tr = np.kron(np.eye(64), r)
        self.x = [tr @ self.base @ tr.conj().T]
        gap = super().export()
        self.raw, loss = embed(self.raw, self.q)
        stamp = tick()
        y = tt(self.raw)
        y.move_center(0)
        self.window_error = np.linalg.norm(solver.physical(y, 0, 6) - self.window(6))
        self.observation += tick() - stamp
        assert loss < 1e-11 and self.window_error < 1e-10
        return gap + loss

    def target(self, u):
        if not u:
            return self.raw
        exact, loss = embed(super().target(u), self.q)
        assert loss < 1e-11
        return exact


def run(seed, out):
    sources()
    rng = np.random.default_rng(seed)
    t = tick()
    f = Exterior()
    charge = tick() - t
    records = []
    data = []
    initial = {}
    for d in range(17):
        t = tick()
        if d:
            f.layer(rng, d - 1)
        charge += tick() - t
        if d in DEPTHS:
            ids = dict(
                case="extended",
                mode="preserve",
                seed=seed,
                n=11,
                W=4,
                R=6,
                j=f.j,
                tau=0.2,
                p=0.5,
                V=0.0,
                ops=2 * d,
            )
            rows, detail = step(f, "preserve", seed, d, initial, ids, charge)
            for r in rows:
                r.update(iso_error=f.drift, window_error=f.window_error)
            records.extend(rows)
            data.extend(detail)
            print(
                seed,
                d,
                rows[0]["bond"],
                [(x["arm"], round(x["cost"], 3), x["decision"]) for x in rows],
                flush=True,
            )
    for key, rows in zip(("cuts", "rows"), (data, records)):
        save(out / f"extended-preserve-{seed}-{key}.csv.gz", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    run(args.seed, args.out)
