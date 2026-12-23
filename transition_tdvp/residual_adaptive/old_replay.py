"""Offline stage-by-stage replays. Exact spin states are never used for evolution."""

import csv
import sys
from unittest.mock import patch

import numpy as np
from scipy import sparse

from ..accumulation_control import lift
from ..adaptive_bond_scaling.design import design, path, read
from ..adaptive_bond_scaling.diagnose import full
from ..adaptive_bond_scaling.worker import setup
from ..adaptive_drive.floor import optimum, unfold
from ..adaptive_drive.worker import advance
from ..compact_siip.ranked import Runner
from ..interacting_scaling.pilot import P, chart
from ..multilayer_scaling.driven import _unpair, matrix
from ..multilayer_scaling.worker import digest, load
from ..noncommuting_drive.protocol import decode
from .old_run import DATA, TEMP

norm = np.linalg.norm
SAMPLES = {
    "9buniform-tail1500": (1, 2, 7, 17, 25, 221),
    "9duniform-tail1500": (1, 2, 7, 17, 25, 55, 162),
    "9buniform-published": (1, 2, 7, 17, 25, 228),
    "9duniform-published": (1, 2, 7, 17, 25, 31, 55, 56),
}


def as_mpo(x):
    """Exact-input diagnostic TT-SVD in an orthonormal Hermitian chart."""
    n = len(x).bit_length() - 1
    paired = unfold(x, 0, n).reshape(1, 4**n, 1)
    core = chart(paired, n, True).reshape(4, -1)
    out = []
    for _ in range(n - 1):
        u, s, v = np.linalg.svd(core, full_matrices=False)
        k = max(1, int(np.count_nonzero(s > 1.0e-14)))
        out.append(P @ u[:, :k].reshape(-1, 4, k))
        core = (s[:k, None] * v[:k]).reshape(4 * k, -1)
    out.append(P @ core.reshape(-1, 4, 1))
    assert norm(matrix(out) - x) < 1.0e-11
    return out


def physical(a, p, block):
    t = chart(block, p.w)
    for c in reversed(a.a.tensors[: p.l]):
        t = ((P @ c).reshape(-1, len(t)) @ t.reshape(len(t), -1)).reshape(len(c), -1, t.shape[-1])
    for c in a.a.tensors[p.l + p.w :]:
        t = (t.reshape(-1, len(c)) @ (P @ c).reshape(len(c), -1)).reshape(len(t), -1, c.shape[-1])
    return _unpair(t, a.n)


def bath_target(x, j, q):
    n = len(x).bit_length() - 1
    u = np.arange(len(x)) ^ (5 << (n - 3 - j))
    rho = x @ x.conj().T
    a = (1 - q) * rho + q * rho[np.ix_(u, u)]
    s, v = np.linalg.eigh(a)
    out = (v * np.sqrt(np.maximum(s, 0))) @ v.conj().T
    assert norm(out @ out - a) < 1.0e-11
    return out


def kick(x, e):
    j, n = e["j"], len(x).bit_length() - 1
    U = sparse.kron(
        sparse.kron(sparse.eye(2**j), decode(e["U"])), sparse.eye(2 ** (n - j - 3)), format="csr"
    )
    return U @ x @ U.getH()


def audit(a, y, e, before, after, method):
    """Observe unmodified trial functions without using observations to choose an update."""
    x = matrix(y)
    sub = []
    start = norm(x - before)
    target = kick(x, e) if e["op"] == "kick" else bath_target(x, e["j"], e["q"])
    previous = x

    def stage(name, z):
        nonlocal previous
        sub.append(
            dict(
                stage=name,
                pre=start,
                root_step=norm(after - before),
                inherited=norm(target - after),
                same=norm(z - target),
                global_error=norm(z - after),
                shift=norm(z - previous),
                displacement=norm(z - x),
                norm_drift=abs(norm(z) - 1),
                hermiticity=norm(z - z.conj().T),
            )
        )
        previous = z

    extra = {}
    if e["op"] == "kick":
        stage("exact_gate", target)
        z, s, _ = advance(a, y, e, 1200, 0.001)
        stage("split", matrix(z))
        assert abs(sub[-1]["shift"] ** 2 - 2 * (1 - np.sqrt(1 - s["discard"]))) < 1.0e-9
    elif method == "lift":
        candidate = lift.trial
        options = []

        def record(obj, p, t, j, d, want):
            result = candidate(obj, p, t, j, d, want)
            move = t - p.b
            if p.q is not None:
                move = move @ p.q.T
            new = p.x + move.reshape(4**p.w, len(p.x), -1).transpose(1, 0, 2)
            assert norm(physical(obj, p, p.x) - x) < 1.0e-10
            options.append(
                (result.state, physical(obj, p, new), physical(obj, p, result.g.act(p.x)))
            )
            return result

        with patch.object(lift, "trial", record):
            z, s, _ = advance(a, y, e, 1200, 0.001)
        pred, fitted = next((t, u) for state, t, u in options if state is a.a)
        stage("prediction", pred)
        stage("unitary", fitted)
        stage("split", matrix(z))
        assert abs(sub[-1]["shift"] - s["displacement"]) < 1.0e-9
        left, width = s["left"], s["width"]
        distance, _, gap = optimum(unfold(x, left, width), unfold(after, left, width))
        assert gap < 1.0e-9 and distance <= sub[-2]["global_error"] + 1.0e-9
        extra = dict(left=left, width=width, floor=distance)
    else:
        mix, force = Runner.mix, Runner.force
        iteration = 0

        def tangent(r, root, target=None):
            nonlocal iteration
            v = force(r, root, target)
            iteration += 1
            stage("projected" + str(iteration), matrix(root.tensors) + matrix(v.tensors))
            return v

        def record(r, root, *terms):
            t = matrix(root.tensors)
            if iteration == 0:
                stage("incoming_cut", t)
            for c, v in terms:
                t = t + c * matrix(v.tensors)
            stage("prediction" if iteration == 0 else "trimmed" + str(iteration), t)
            q = mix(r, root, *terms)
            stage("retract" + str(iteration), matrix(q.tensors))
            return q

        with patch.object(Runner, "mix", record), patch.object(Runner, "force", tangent):
            z, s, _ = advance(a, y, e, 1200, 0.001)
        assert iteration and not s["attempts"]
        if z is not None:
            assert norm(previous - matrix(z)) < 1.0e-10
    return z, [dict(status=s.get("status", "complete"), **extra, **r) for r in sub]


def replay(key):
    case = key.split("-")[0]
    events = design(case, 75)[-1]
    r = read(DATA / (key + ".json.gz"))
    grades = read(DATA / (key + ".scores.json.gz"))["states"]
    opts = r["opts"]
    m = opts["method"]
    a, y = setup(load(path(case)), r["M"], opts)
    for i in range(1, max(SAMPLES[key]) + 1):
        e = events[i - 1]
        if i not in SAMPLES[key]:
            if m == "lift":
                y, _, _ = advance(a, y, e, 1200, 0.001)
            continue
        call = r["calls"][i - 1]
        before, after = full(case, i - 1), full(case, i)
        if m == "siip":
            y = load(TEMP / key / f"{i - 1}.npz")
        assert digest(y) == call["input"]
        y, actual = audit(a, y, e, before, after, m)
        if y is not None:
            assert digest(y) == call["output"]
            assert abs(actual[-1]["global_error"] - grades[i + 1]["raw"]) < 1.0e-10
        else:
            assert "output" not in call
        # Isolated diagnostic. Supply the true incoming principal root, without
        # allowing the launcher's initial conversion cut to displace that root.
        b, x = setup(as_mpo(before), r["M"], dict(opts, bath=1.0e-13) if m == "lift" else opts)
        if m == "lift":
            b.bath = opts["bath"]
        assert norm(matrix(x) - before) < 1.0e-10
        _, exact = audit(b, x, e, before, after, m)
        print(
            key,
            i,
            actual[-1]["status"],
            actual[-1]["global_error"],
            exact[-1]["global_error"],
            flush=True,
        )
        for source, rows in (("actual", actual), ("exact", exact)):
            for row in rows:
                yield dict(key=key, event=i, op=e["op"], source=source, **row)


def check():
    with (DATA / "replay.csv").open() as f:
        rows = list(csv.DictReader(f))
    for key, samples in SAMPLES.items():
        grades = read(DATA / (key + ".scores.json.gz"))["states"]
        for i in samples:
            for src in ("actual", "exact"):
                xx = [
                    x
                    for x in rows
                    if x["key"] == key and int(x["event"]) == i and x["source"] == src
                ]
                p = xx[-1]
                for pos, x in enumerate(xx):
                    a, b, c = map(float, (x["same"], x["inherited"], x["global_error"]))
                    assert abs(a - b) - 1.0e-10 <= c <= a + b + 1.0e-10
                    if pos:
                        assert (
                            abs(c - float(xx[pos - 1]["global_error"]))
                            <= float(x["shift"]) + 1.0e-10
                        )
                if p["op"] == "kick":
                    assert [x["stage"] for x in xx] == ["exact_gate", "split"]
                    assert abs(float(xx[0]["global_error"]) - float(p["pre"])) < 1.0e-7

                if src == "actual":
                    assert abs(float(p["pre"]) - grades[i]["raw"]) < 1.0e-10
                    if p["status"] == "complete":
                        assert abs(float(p["global_error"]) - grades[i + 1]["raw"]) < 1.0e-10
                    else:
                        assert i == len(grades) - 1
                else:
                    assert float(p["pre"]) < 1.0e-10
                if p["floor"]:
                    assert (
                        xx[-2]["stage"] == "unitary"
                        and float(p["floor"]) < float(xx[-2]["global_error"]) + 1.0e-9
                    )
    print("Offline stage replays checked")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        out = [x for k in SAMPLES for x in replay(k)]
        with (DATA / "replay.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        check()
