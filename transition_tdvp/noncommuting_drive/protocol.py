"""Predeclared physical schedules. No solver or observer results are read here."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("DRIVE_OUT", HERE / "data")).resolve()
WORK = Path(os.environ.get("DRIVE_WORK", DATA / "scratch")).resolve()
INPUT = HERE.parent / "multilayer_scaling/inputs"
BASE = "4f9f97a822296645eac329b08bbfec2f3ef00194"
N, M, T = 11, 25, math.log(2)
CASES = {
    c + s: (v, p)
    for s, p in [("weak", 2e-6), ("half", 0.5), ("zero", 0.0), ("40", 0.4)]
    for c, v in [("b", 0.0), ("d", 0.5)]
}
ORDER = ("bweak", "bhalf", "dweak", "dhalf", "bzero", "dzero", "b40", "d40")
METHODS = ("lift", "siip")
OPTIONS = dict(lift={}, siip=dict(stopping="legacy", budget="legacy"))
LIMIT = 900
CUT = 1e-12
THREADS = "VECLIB_MAXIMUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS".split()


def gate(v):
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0, -1.0])

    def rot(angle, a):
        return np.cos(angle) * np.eye(8) - 1j * np.sin(angle) * a

    return rot(np.pi * v / 8, np.kron(np.kron(z, z), np.eye(2))) @ rot(
        np.pi / 4, np.kron(np.kron(y, z), y)
    )


def encode(a):
    return [a.real.tolist(), a.imag.tolist()]


def decode(parts):
    return np.array(parts[0]) + 1j * np.array(parts[1])


def schedule(v, p):
    rows = []
    k = 0
    for layer in range(1, 6):
        for j in range(0, 9, 2):
            k += 1
            rows.append(dict(event=len(rows) + 1, k=k, layer=layer, j=j, op="bath", q=p))
        if layer < 5:
            rows.append(
                dict(
                    event=len(rows) + 1,
                    k=k,
                    layer=layer,
                    j=2 * (layer - 1),
                    op="kick",
                    U=encode(gate(v)),
                )
            )
    return rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_obj(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source(c):
    return INPUT / ("11" + c[0] + ".npz")


def plan():
    configs = {}
    for c in ORDER:
        v, p = CASES[c]
        s = source(c)
        events = schedule(v, p)
        configs[c] = dict(
            v=v,
            p=p,
            source=str(s.relative_to(ROOT)),
            sha256=sha(s),
            digest=json.loads(s.with_suffix(".json").read_text())["hash"],
            schedule_sha256=hash_obj(events),
            events=events,
        )
    files = [HERE / f for f in ("protocol.py", "worker.py", "launch.py")]
    files += [
        HERE.parent / f
        for f in (
            "accumulation_control/lift.py",
            "accumulation_control/siip.py",
            "interacting_scaling/policy.py",
            "interacting_scaling/pilot.py",
            "adaptive_local_lift/solver.py",
            "study_b_prepared_siip/solver.py",
            "study_b_prepared_siip/driver.py",
            "multilayer_scaling/grade.py",
        )
    ]
    return dict(
        base=BASE,
        n=N,
        t=T,
        M=M,
        options=OPTIONS,
        siip_kick_cut=CUT,
        limit_seconds=LIMIT,
        guard=2e-6,
        observer_radius=2e-7,
        goal=0.01,
        small=0.0001,
        large=0.1,
        matched_kick=dict(cap=32, cut=3e-5),
        order=ORDER,
        configs=configs,
        fresh="For every failed path, union of width 4 and 6 peak sites of every subsequent layer, ties by earliest event. Input reconstruction <= 1e-7. Isolated calls only.",
        sha256={str(f.relative_to(ROOT)): sha(f) for f in files},
    )


def snap(tag, i):
    return WORK / tag / f"{i}.npz"


def log(tag):
    return DATA / "runs" / (tag + ".json.gz")
