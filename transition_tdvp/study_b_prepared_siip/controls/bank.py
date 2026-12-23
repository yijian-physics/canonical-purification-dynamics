"""Generate the common physical amplitudes and the independent control diagnostics."""

import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from time import perf_counter as now
from time import process_time

import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo

from ...adaptive_spatial_siip.crossing_reference import matrix
from ...cmi_loss_complexity.scramble import physics
from ...cmi_loss_complexity.scramble.extend import Exterior, embed
from ...dynamical_markov.spatial_reference import chain_overlap
from ...interacting_scaling.probes.observe import (
    bridge,
    initialize,
    joins,
    model,
    norm,
    reduced,
    ref,
    rss,
)

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "matrix.json").read_text())
EXTRA = json.loads((HERE / "extensions.json").read_text())
BANK = Path(os.environ.get("PREPARED_CONTROL_BANK", "/private/tmp/prepared-dec21/controls"))
META = HERE / "inputs"
EXPOSURE = CONFIG["exposure"]
GUARD = CONFIG["guard_per_input"]
PROB = -0.5 * np.expm1(-2 * EXPOSURE)
assert EXPOSURE == bridge.S and PROB == bridge.A
assert CONFIG["bridge"]["t"] == model.TC


def digest(y):
    h = hashlib.sha256()
    for a in y:
        h.update(np.array(a.shape, dtype="<i8").tobytes())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False, default=lambda x: x.item())
        f.write("\n")


def amplitude(x, n):
    a = matrix_to_mpo(x, n).tensors
    return a, norm(matrix(a) - x)


def names():
    for h in CONFIG["half_sizes"]:
        yield f"join{h}", "bridge", h, 0, 0
    for mode in CONFIG["scramble"]:
        opts = CONFIG["strong" if mode == "strong" else "exterior"]
        for i, seed in enumerate(opts["seeds"]):
            for d in opts["depths"]:
                if i == 0 or d:
                    yield f"{mode}-{seed}-{d}", mode, 7, seed, d

    for i, seed in enumerate(EXTRA["legacy_exterior"]["seeds"]):
        for d in EXTRA["legacy_exterior"]["depths"]:
            if i == 0 or d:
                yield f"legacy-{seed}-{d}", "legacy", 7, seed, d


def flip(x, mask):
    a = np.arange(len(x)) ^ mask
    return x[np.ix_(a, a)]


def window8(a, q):
    # Exterior spans the last five sites. Only the first two belong to W8.
    return np.einsum(
        "aci,risj,bcj->rasb",
        q.reshape(4, 8, 2),
        a.reshape(64, 2, 64, 2),
        q.reshape(4, 8, 2).conj(),
        optimize=True,
    ).reshape(256, 256)


def scrambled(a, q):
    n = 7 if q is None else 11
    j = 2
    b = (1 - PROB) * a + PROB * flip(a, 3 << 3)
    ent = ref.entropy
    loss = []
    for w in (4, 6, 8):
        if w >= n:
            continue
        l = max(0, j - (w - 2) // 2)
        part = lambda x: window8(x, q) if w == 8 else reduced(x, 7, range(l, l + w))
        loss.append(dict(w=w, left=l, loss=(ent(b) - ent(a)) - (ent(part(b)) - ent(part(a)))))
    return loss, b


def compile_one(mode, h, seed, d):
    join = mode == "bridge"
    params = (
        EXTRA["legacy_exterior"]
        if mode == "legacy"
        else (CONFIG["bridge"] if join else CONFIG["scramble"][mode])
    )
    a = ref.bath_layer(ref.rho(h, params["V"], params["t"]), params["bath_p"])
    root = ref.root(a)
    iso = None
    if join:
        raw = joins.convert(root, h)
        n, j = h * 2, h - 1
    elif mode == "strong":
        for layer in list(physics.sequence("strong", "change", seed))[: d + 1]:
            for i, u in layer:
                root = physics.conjugate(root, i, u)
                a = physics.conjugate(a, i, u)
        raw = amplitude(root, h)[0]
        n, j = h, 2
    else:
        # Exactly the same exterior circuit and initial isometry as the prior experiment.
        rng = np.random.default_rng(seed)
        ext = object.__new__(Exterior)
        ext.iso = np.eye(32, dtype=complex)[:, [0, 16]]
        for k in range(d):
            ext.layer(rng, k)
        assert norm(ext.iso.conj().T @ ext.iso - np.eye(2)) < 1e-12
        iso, r = np.linalg.qr(ext.iso)
        if mode == "legacy":
            tr = np.kron(np.eye(64), r)
            root = tr @ root @ tr.conj().T
            a = tr @ a @ tr.conj().T
        raw = amplitude(root, h)[0]
        n, j = h + 4, 2
    length = norm(matrix(raw))
    raw[-1] = raw[-1] / length
    gap = norm(matrix(raw) - root)
    if iso is not None:
        raw, extra = embed(raw, iso)
        gap += extra
    return (
        raw,
        root,
        a,
        iso,
        dict(
            mode=mode,
            n=n,
            half=h if join else None,
            seed=seed,
            depth=d,
            V=params["V"],
            t=params["t"],
            bath_p=params["bath_p"],
            j=j,
            op=CONFIG["channel"],
            exposure=EXPOSURE,
            probability=PROB,
            basis="computational, big endian, paired row then column",
            input_radius=gap,
        ),
    )


def check(raw, root, a, iso, row):
    h = row["half"]
    assert norm(root @ root - a) < 1e-10
    drift = abs(chain_overlap(raw, raw) - 1)
    assert drift < 1e-10 and row["input_radius"] < 1e-8
    if h:
        branch = max(norm(root @ flip(root, mask)) for mask in (1, 1 << (h - 1)))
        assert branch < 1e-10
        geom = []
        for w in (4, 6, 8):
            ci, co, v = bridge.losses(a, h, w // 2)
            geom.append(dict(w=w, left=h - w // 2, loss=v, incoming=ci, outgoing=co))
        _, gap = amplitude(root, h)
        row.update(orthogonality=branch, reference_gap=gap)
    else:
        geom, b = scrambled(a, iso)
        if iso is not None:
            row["isometry"] = norm(iso.conj().T @ iso - np.eye(2))
            assert row["isometry"] < 1e-12
        # For diagnostics compare to a fresh, unscrambled density at the same parameters.
        base = ref.bath_layer(ref.rho(7, row["V"], row["t"]), row["bath_p"])
        _, base_y = scrambled(base, None)
        spectra = max(
            norm(np.linalg.eigvalsh(y) - np.linalg.eigvalsh(x)) for y, x in [(a, base), (b, base_y)]
        )
        local = max(
            norm(reduced(y, 7, range(1, 5)) - reduced(x, 7, range(1, 5)))
            for y, x in [(a, base), (b, base_y)]
        )
        assert max(spectra, local) < 1e-10
        row.update(spectra=spectra, window4=local)
    row.update(
        geom=geom,
        digest=digest(raw),
        bonds=[x.shape[-1] for x in raw[:-1]],
        rank=max(x.shape[-1] for x in raw),
        drift=drift,
        guard=GUARD * (2 if h else 1),
        storage=sum(x.nbytes for x in raw),
        effective=joins.complexity(raw),
    )


def build(key, mode, h, seed, d, check_only=False):
    meta = META / (key + ".json")
    target = BANK / (key + ".npz")
    if meta.exists() and target.exists() and not check_only:
        return
    tic, proc = now(), process_time()
    raw, x, a, q, row = compile_one(mode, h, seed, d)
    row.update(key=key, prep_wall=now() - tic, prep_cpu=process_time() - proc)
    tic, proc = now(), process_time()
    check(raw, x, a, q, row)
    row.update(observe_wall=now() - tic, observe_cpu=process_time() - proc)
    if meta.exists():
        orig = json.loads(meta.read_text())
        # Degenerate TT gauges can differ across LAPACK calls. Preserve the exact solver input.
        archive = META / (key + ".npz.gz")
        if archive.exists():
            with np.load(
                io.BytesIO(gzip.decompress(archive.read_bytes())), allow_pickle=False
            ) as f:
                raw = [f[f"arr_{i}"] for i in range(len(f.files))]
            assert mode == "bridge" and norm(matrix(raw) - x) < 1e-10
            row["digest"] = digest(raw)
        assert orig["digest"] == row["digest"], (key, "tensor hash mismatch")
        assert all(abs(g["loss"] - p["loss"]) < 1e-10 for g, p in zip(orig["geom"], row["geom"]))
    if not target.exists():
        tic, proc = now(), process_time()
        with target.open("xb") as f:
            np.savez(f, *raw)
        row.update(
            save_wall=now() - tic,
            save_cpu=process_time() - proc,
            archive_bytes=target.stat().st_size,
            rss=rss(),
        )
    if not meta.exists():
        write(meta, row)
    current, _ = read(key)
    assert digest(current) == row["digest"]
    print(
        key,
        row["rank"],
        row["effective"][0],
        *(round(g["loss"], 7) for g in row["geom"]),
        flush=True,
    )


def read(key):
    meta = json.loads((META / (key + ".json")).read_text())
    with np.load(BANK / (key + ".npz"), allow_pickle=False) as f:
        y = [f[f"arr_{i}"] for i in range(len(f.files))]
    assert digest(y) == meta["digest"]
    for a in y:
        a.flags.writeable = False
    return y, meta


if __name__ == "__main__":
    initialize()
    META.mkdir(exist_ok=True)
    BANK.mkdir(parents=True, exist_ok=True)
    for spec in names():
        build(*spec, check_only="--check" in sys.argv)
