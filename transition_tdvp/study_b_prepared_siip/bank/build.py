"""Offline generation from the physical generator. No S-II-P operations."""

from pathlib import Path
from time import perf_counter, process_time
import argparse
import hashlib
import json
import os
import numpy as np

from ...interacting_scaling.probes.observe import (
    ref,
    model,
    bridge,
    digest,
    matrix,
    matrix_to_mpo,
    rss,
    widths,
    start,
    reduced,
    initialize,
)
from ...interacting_scaling.probes.isolated import cases
from ...adaptive_spatial_siip.crossing_reference import matrix as dense
from .cores import FOLDER, restore

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("PREPARED_BANK", "/private/tmp/prepared-dec21/bank"))
INDEX = HERE / "index.json"
TC = float(model.TC)


def channel(a, n, j, d, p):
    flip = np.arange(len(a)) ^ ((1 << (n - j - 1)) | (1 << (n - j - d)))
    return (1 - p) * a + p * a[np.ix_(flip, flip)]


def gains(a, b, n, j, d):
    ds = ref.entropy(b) - ref.entropy(a)
    row = dict(j=j)
    for w in widths(n):
        l = start(n, j, d, w)
        sites = range(l, l + w)
        row[f"left{w}"] = l
        row[f"L{w}"] = ds - ref.entropy(reduced(b, n, sites)) + ref.entropy(reduced(a, n, sites))
        assert row[f"L{w}"] > -1e-10
    return row


def specs():
    for n in (9, 7):
        for v in (0.5, 1.4):
            yield f"s{n}v{v:g}", (n, v, TC, "second", 2)
    for n, v, t in reversed(cases()):
        yield f"i{n}v{v:g}t{t:g}", (n, v, t, "interior", n // 2 - 1)
    for k in (6, 5, 7, 4, 8, 3, 9, 0, 1, 2, 10, 11):
        for n in (7, 9):
            for v in (0.5, 1.4):
                yield f"l{n}v{v:g}k{k}", (n, v, float(model.TIMES[k]), "layer", 0)

    for key, r in json.loads((HERE / "scan.json").read_text())["chosen"].items():
        yield key, (r["n"], r["v"], r["t"], "second" if r["j"] else "first", r["j"])


def holdout():
    yield "i7v0.83t0.85", (7, 0.83, 0.85, "interior", 2, 0.37)
    yield "s9v0.83", (9, 0.83, TC, "second", 2)
    for n in (7, 9):
        yield f"l{n}v0.83k6", (n, 0.83, TC, "layer", 0)


def rotate(a, theta):
    if not theta:
        return a
    phase = np.exp(1j * theta * np.array([bin(j).count("1") for j in range(len(a))]))
    return (phase[:, None] * a) * phase.conj()[None, :]


def make(key, n, v, t, kind, j, theta=0.0, *, original=None):
    path = OUT / f"{key}.npz"
    cpu = process_time()
    tick = perf_counter()
    d = 2 if kind == "interior" else 3
    p = float(bridge.A) if kind == "interior" else float(-np.expm1(-t))
    a = ref.rho(n, v, t)
    if kind in ("first", "second"):
        for pos in range(0, j, 2):
            a = channel(a, n, pos, d, p)
    a = rotate(a, theta)
    x = ref.root(a)
    if original is not None and (FOLDER / f"{key}.gz").exists():
        y = restore(key, original)
        gap = float(np.linalg.norm(dense(y) - x))
    else:
        obj = matrix_to_mpo(x, n)
        y = obj.tensors
        gap = float(np.linalg.norm(matrix(obj) - x))
    assert gap < 1.0e-10 and abs(np.linalg.norm(x) - 1) < 1.0e-10
    residue = float(np.linalg.norm(x @ x - a))
    assert residue < 1e-10
    h = digest(y)
    if original is not None:
        assert hashlib.sha256(a.tobytes()).hexdigest() == original["rho_hash"], key
        assert gap + original["gap"] < 1e-10, key
    prep = perf_counter() - tick
    t0 = perf_counter()
    maps = []
    before = a
    for pos in range(0, n - 2, 2) if kind == "layer" else [j]:
        b = rotate(channel(rotate(before, -theta), n, pos, d, p), theta)
        maps.append(gains(before, b, n, pos, d))
        before = b
    obs = perf_counter() - t0
    t0 = perf_counter()
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, rho=a, **{f"y{i}": tensor for i, tensor in enumerate(y)})
    path.with_suffix(".partial").replace(path)
    serialization = perf_counter() - t0
    t0 = perf_counter()
    with np.load(path, allow_pickle=False) as obj:
        assert digest([obj[f"y{i}"] for i in range(n)]) == h
        assert np.array_equal(obj["rho"], a)
    load = perf_counter() - t0
    assert rss() < 2048 and perf_counter() - tick < 600
    data = dict(
        n=n,
        v=v,
        t=t,
        kind=kind,
        j=j,
        d=d,
        p=p,
        gap=gap,
        residue=residue,
        hash=h,
        bonds=[m.shape[-1] for m in y[:-1]],
        maps=maps,
        rho_hash=hashlib.sha256(a.tobytes()).hexdigest(),
        size=path.stat().st_size,
        preparation=prep,
        loss_time=obs,
        serialization=serialization,
        load=load,
        cpu=process_time() - cpu,
        rss=rss(),
    )
    if theta:
        data["theta"] = theta
    for w in widths(n):
        losses = [m[f"L{w}"] for m in maps]
        data[f"L{w}"] = losses if kind == "layer" else losses[0]
    return data


def checked(key, meta):
    """Read and check an in-memory worker copy, accepting numerical TT gauge changes."""
    with np.load(OUT / f"{key}.npz", allow_pickle=False) as f:
        a = f["rho"]
        y = [f[f"y{i}"] for i in range(meta["n"])]
    assert hashlib.sha256(a.tobytes()).hexdigest() == meta["rho_hash"], key
    h = digest(y)
    if h != meta["hash"]:
        assert not (FOLDER / f"{key}.gz").exists(), key
        assert np.linalg.norm(dense(y) - ref.root(a)) + meta["gap"] < 1e-10, key
    return h


def put(dst, data):
    temp = dst.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(dst)


def build(options, available):
    OUT.mkdir(exist_ok=True, parents=True)
    chosen = options or list(available)
    data = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    dest = OUT / "digests.json"
    hashes = json.loads(dest.read_text()) if dest.exists() else {}
    for key in chosen:
        if key in data and (OUT / f"{key}.npz").is_file():
            hashes[key] = checked(key, data[key])
            continue
        row = make(key, *available[key], original=data.get(key))
        if key not in data:
            data[key] = row
            put(INDEX, data)
        hashes[key] = row["hash"]
        print(key, row["bonds"], row["L4"], row["L6"], flush=True)
    put(dest, hashes)


def main():
    initialize()
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    build(args.names, dict(holdout() if args.holdout else specs()))


if __name__ == "__main__":
    main()
