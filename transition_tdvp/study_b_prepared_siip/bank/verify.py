"""Cross-check the small physical archive using a full-basis Taylor density integrator."""

from itertools import groupby
from time import perf_counter, process_time
import argparse
import hashlib
import json
import numpy as np
from ...adaptive_spatial_siip.crossing_reference import matrix as dense
from ...adaptive_local_lift.natural import loss
from ...interacting_scaling.physical.direct import segment
from ...interacting_scaling.probes.observe import rss
from .build import HERE, INDEX, OUT, ref, digest, model, initialize, holdout, specs

norm = np.linalg.norm


def unitary(n, j, d):
    return model.spin(n, {j: model.X, j + d - 1: model.X})


def mix(a, n, j, d, p):
    w = unitary(n, j, d)
    return (1 - p) * a + p * (w @ a @ w.getH())


def conj(a, theta):
    if not theta:
        return a
    n = len(a).bit_length() - 1
    D = np.diag([1, np.exp(1j * theta)])
    U = model.spin(n, {j: D for j in range(n)})
    return U @ a @ U.getH()


def cross(key, data, sig):
    """The archive root and physical loss must agree without any gauge adjustment."""
    n, j, d, p = (data[k] for k in ("n", "j", "d", "p"))
    theta = data.get("theta", 0)
    if data["kind"] == "second":
        for pos in range(0, j, 2):
            sig = mix(sig, n, pos, d, p)
    sig = conj(sig, theta)
    with np.load(OUT / f"{key}.npz", allow_pickle=False) as obj:
        y = [obj[f"y{i}"] for i in range(n)]
        a = obj["rho"]
    assert hashlib.sha256(a.tobytes()).hexdigest() == data["rho_hash"]
    h = digest(y)
    assert h == json.loads((OUT / "digests.json").read_text())[key]
    if h == data["hash"]:
        assert [g.shape[-1] for g in y[:-1]] == data["bonds"]
    assert all(g.shape[1] == 4 for g in y)
    Y = dense(y)
    error = norm(Y - ref.root(a))
    assert error + data["gap"] < 1e-10
    assert abs(norm(Y) - 1) < 1e-10
    assert norm(Y - Y.conj().T) < 1e-10
    start_error = norm(Y - ref.root(sig))
    roots = [start_error]
    densities = [norm(sig - a)]
    cmi = []
    for event in data["maps"]:
        j = event["j"]
        b = conj(mix(conj(sig, -theta), n, j, d, p), theta)
        target = conj(mix(conj(a, -theta), n, j, d, p), theta)
        roots.append(norm(ref.root(b) - ref.root(target)))
        densities.append(norm(b - target))
        for w in [4, 6, 8]:
            if w >= n:
                continue
            _, _, measured = loss(sig, b, n, {j, j + d - 1}, event[f"left{w}"], w)
            cmi.append(abs(measured - event[f"L{w}"]))
        sig, a = b, target
    assert max(roots) < 2e-6 and max(densities) < 1e-10 and max(cmi) < 1e-10
    return dict(
        key=key,
        density=max(densities),
        input=start_error,
        reference=max(roots),
        loss=max(cmi),
        endpoints=len(roots),
        windows=len(cmi),
    )


def main(blind=False):
    initialize()
    archive = json.loads(INDEX.read_text())
    keys = dict(holdout() if blind else specs())
    name = "validation_holdout" if blind else "validation"
    logs = []
    for (n, v), group in groupby(sorted(keys, key=keys.get), key=lambda k: keys[k][:2]):
        a = np.zeros((2**n, 2**n), complex)
        a[0, 0] = 1
        prev = 0.0
        tick = perf_counter()
        cpu = process_time()
        metrics = []
        for key in group:
            t = keys[key][2]
            if t > prev:
                a = segment(a, v, t - prev)
            assert norm(a - a.conj().T) < 1e-10 and abs(np.trace(a) - 1) < 1e-10
            metrics.append(cross(key, archive[key], a))
            prev = t
        wall = perf_counter() - tick
        logs.append(dict(n=n, v=v, checks=metrics, wall=wall, cpu=process_time() - cpu, rss=rss()))
        assert wall < 600 and rss() < 2048
        print(n, v, len(metrics), round(wall, 2), max(r["reference"] for r in metrics), flush=True)
    path = HERE / f"{name}.json"
    if path.exists():
        old = json.loads(path.read_text())
        for a, b in zip(logs, old):
            assert [r["key"] for r in a["checks"]] == [r["key"] for r in b["checks"]]
        assert len(logs) == len(old)
    else:
        with path.open("x") as f:
            json.dump(logs, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    main(parser.parse_args().holdout)
