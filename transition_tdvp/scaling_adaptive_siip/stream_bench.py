"""Independent source contraction controls. No operator updates use these bypasses."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tracemalloc
from time import perf_counter

import numpy as np

from ..adaptive_spatial_siip.transfer_runs import rss
from ..adaptive_spatial_siip.transfer_scale import grid, scale_input
from ..compact_siip import adaptive as base, source, stream

CASES = {
    "pump24": (15, 0),
    "pump32": (17, 0),
    "pump40": (18, 0),
    "ring": (0, 17),
    "polarized": (11, 2),
}
LIMIT = 6_000_000
HERE = Path(__file__).resolve().parent


def hashes():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            Path(source.__file__),
            Path(stream.__file__),
            Path(base.__file__),
            HERE.parent / "pump_scaling/kernels.py",
            HERE.parent / "adaptive_spatial_siip/transfer_scale.py",
        ]
    }


def capture(name, folder):
    """Replay Policy() up to the call, recording its exact unmodified tensors."""
    index, stop = CASES[name]
    y, times, g, _ = scale_input(grid()[index])

    class Probe(base.Runner):
        def force(self, x, target=None):
            if self.info["forces"] == stop:
                np.savez(folder / "fixture.npz", *x.tensors, *self.source.cores)
                raise StopIteration
            return super().force(x, target)

    r = Probe(base.Policy(), seconds=None)
    r.accept(times[0], y)
    try:
        r.coupled(times, g)
    except StopIteration:
        return
    raise AssertionError("did not reproduce the requested call")


def selected(n):
    # Skip the structurally empty complement blocks at the boundaries.
    return (2, n // 2 - 1, n - 3)


def sample_old(x, space, w):
    """Use exactly the old order at three cuts without its entire expanded cache."""
    f = space.frame
    suffix = np.ones((1, 1, 1, 1))
    right = {}
    for j in reversed(range(1, x.n)):
        a = x.tensors[j].transpose(2, 1, 0)
        tile = source.squared_tile(suffix, a, w[j].transpose(3, 1, 2, 0))
        if j - 1 in selected(x.n):
            right[j - 1] = tile.transpose(2, 3, 4, 1, 0).reshape(-1, 4 * tile.shape[0])
        if j >= 2:
            suffix = np.tensordot(f.right.tensors[j].conj(), tile, axes=((1, 2), (1, 0)))
    prefix = np.ones((1, 1, 1, 1))
    out = []
    for j, basis in enumerate(f.complements):
        tile = source.squared_tile(prefix, x.tensors[j], w[j])
        left = tile.reshape(4 * len(prefix), -1)
        if j in right:
            out.append((basis.conj().T @ (left @ right[j])).real.ravel())
        if j < x.n - 2:
            prev = f.left.tensors[j].reshape(len(left), -1)
            prefix = (prev.conj().T @ left).reshape(prev.shape[1], *tile.shape[2:])
    return np.concatenate(out)


def time_call(call):
    tracemalloc.start()
    t = perf_counter()
    u = call()
    dt = perf_counter() - t
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return u, dict(seconds=dt, traced_bytes=peak, rss_mib=rss())


def channel_trial(x, f, w):
    """Try one incoming generator channel at a time on a central open tile."""
    prefix = np.ones((1, 1, 1, 1))
    j = x.n // 2
    for i in range(j):
        tile = source.squared_tile(prefix, x.tensors[i], w[i])
        left = tile.reshape(4 * len(prefix), -1)
        prev = f.left.tensors[i].reshape(len(left), -1)
        prefix = (prev.conj().T @ left).reshape(prev.shape[1], *tile.shape[2:])

    def channels():
        out = None
        for c in range(len(w[j])):
            t = source.squared_tile(prefix[:, c : c + 1], x.tensors[j], w[j][c : c + 1])
            if out is None:
                out = t
            else:
                out += t
            del t
        return out

    a, old = time_call(lambda: source.squared_tile(prefix, x.tensors[j], w[j]))
    b, new = time_call(channels)
    return dict(shape=list(a.shape), old=old, channels=new, error=relative(a, b))


def measure(name, mode, folder):
    with np.load(folder / "fixture.npz") as data:
        arrays = list(data.values())
    n = len(arrays) // 2
    x = base.tt(arrays[:n])
    s = source.FactorizedSource.__new__(source.FactorizedSource)
    s.cores = tuple(arrays[n:])
    z = base.make_space(x)
    f = z.frame
    digest = hashlib.sha256()
    for a in [*arrays, *f.left.tensors, *f.right.tensors, *f.complements]:
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    sparse = name == "pump40"
    if mode == "old":
        u, row = time_call((lambda: sample_old(x, z, s.cores)) if sparse else (lambda: s(x, z)))
    else:
        info = {}
        limit = 500_000 if mode == "tight" else LIMIT
        u, row = time_call(lambda: stream.project(x, z, s, info, limit=limit))
        row.update(limit=limit, **info)
        if sparse:
            u = np.concatenate([u[f.offsets[j] : f.offsets[j + 1]] for j in selected(n)])
    row.update(
        sha256=digest.hexdigest(),
        entries=len(u),
        dimension=f.dimension,
        ranks=list(f.ranks),
        generator=[a.shape[-1] for a in s.cores],
        expanded_bytes=sum(
            64 * f.ranks[i + 2] * w.shape[-1] * a.shape[-1] ** 2
            for i, (a, w) in enumerate(zip(x.tensors[:-1], s.cores))
        ),
    )
    if mode == "old" and name == "pump24":
        row["tile"] = channel_trial(x, f, s.cores)
    np.save(folder / (mode + ".npy"), u)
    (folder / (mode + ".json")).write_text(json.dumps(row, indent=2))


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1.0e-300))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name, (index, force) in CASES.items():
        row = dict(case=index, force=force, hashes=hashes())
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            capture(name, folder)
            for mode in ["old", "stream", "tight"] if name == "pump24" else ["old", "stream"]:
                subprocess.run(
                    [sys.executable, "-m", __spec__.name, "--worker", name, mode, t], check=True
                )
                row[mode] = json.loads((folder / (mode + ".json")).read_text())
                if mode != "old":
                    row[mode]["error"] = relative(
                        np.load(folder / "old.npy"), np.load(folder / (mode + ".npy"))
                    )
        (out / (name + ".json")).write_text(json.dumps(row, indent=2) + "\n")
        print(name, row["stream"], flush=True)
    audit(out)


def audit(out):
    assert {p.stem for p in out.glob("*.json")} == set(CASES)
    for name, (index, force) in CASES.items():
        row = json.loads((out / (name + ".json")).read_text())
        assert (row["case"], row["force"]) == (index, force)
        assert row["hashes"] == hashes()
        old, new = row["old"], row["stream"]
        ranks = old["ranks"]
        n = len(ranks) - 1
        assert grid()[index].n == n
        estimate = 16 * max(ranks) ** 3 * max(old["generator"])
        assert (estimate > LIMIT) == (name in {"pump40", "ring", "polarized"})
        for result in [new, row["tight"]] if name == "pump24" else [new]:
            assert all(
                result[k] == old[k]
                for k in ("sha256", "entries", "dimension", "ranks", "generator", "expanded_bytes")
            )
            assert 0 < result["stream_cache"] < result["stream_peak"] <= result["limit"]
            assert result["stream_calls"] == 1 and result["stream_slices"] >= 2 * n - 3
            assert result["error"] < 1.0e-10 and result["seconds"] > 0 and old["seconds"] > 0
            if name == "pump40":
                assert (
                    0 < result["entries"] < result["dimension"] and result["stream_recompute"] > 0
                )
            else:
                assert result["entries"] == result["dimension"]
                assert result["traced_bytes"] < old["traced_bytes"]
        assert new["limit"] == LIMIT
        if name == "pump24":
            assert row["tight"]["limit"] == 500_000 and row["tight"]["stream_recompute"] > 0
            assert old["tile"]["error"] < 1.0e-12
        print(name, max(ranks), old["traced_bytes"], new["traced_bytes"], new["error"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "stream_data")
    p.add_argument("--worker", nargs=3)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.worker:
        name, mode, folder = args.worker
        measure(name, mode, Path(folder))
    elif args.run:
        run(args.out)
    else:
        audit(args.out)
