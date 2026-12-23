"""Path definitions. The worker receives physical inputs, events and numerical settings only."""

import math, os, re
from pathlib import Path
from ..noncommuting_drive.protocol import WORK, INPUT, gate, encode, sha, hash_obj, T
from ..multilayer_scaling.config import read, save, split
from ..adaptive_drive.design import POLICIES

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SCALE_OUT", HERE / "data")).resolve()
P = dict(
    weak=2e-6,
    half=0.5,
    zero=0.0,
    forty=0.4,
    uniform=7.5e-6,
    merged=0.000125,
    split=split(0.000125, 16),
)
SIZES = (9, 11, 13, 15, 19, 23, 31, 47, 63)
BASE = "a71c417cbe37eb40e59c23b24a8ab36468464bf6"


def design(case, D=None):
    n, c, s, bulk = re.fullmatch(r"(\d+)([bd])([a-z]+?)(bulk)?", case).groups()
    n = int(n)
    v = 0.0 if c == "b" else 0.5
    D = D or (75 if s == "uniform" else 5)
    m = n // 2
    assert n % 2 and D >= 1
    times = 16 if s == "split" else 1
    events = []
    k = 0
    for l in range(1, D + 1):
        for j in range(0, n - 2, 2):
            for _ in range(times):
                k += 1
                events.append(dict(event=len(events) + 1, k=k, layer=l, j=j, op="bath", q=P[s]))
        if l < D:
            j = 2 * ((l - 1 + (max(0, (m - 4) // 2) if bulk else 0)) % m)
            events.append(
                dict(event=len(events) + 1, k=k, layer=l, j=j, op="kick", U=encode(gate(v)))
            )
    return n, v, P[s], events


def ref(case):
    return DATA / "refs" / f"{case}.json.gz"


def roots(case):
    return WORK / "roots" / case


def envelope(p, k):
    return math.sqrt(-2 * math.expm1(0.5 * k * math.log1p(-p)))


def source(case):
    return INPUT / (re.match(r"\d+[bd]", case)[0] + ".npz")


OPTIONS = {
    **POLICIES,
    "cap32": dict(method="lift", cap=32),
    "tight": dict(method="siip", scale=0.6, iterations=2),
}
LIMITS = dict(scan=20, normal=65, long=180, bench=480)


def name(case, D, key, r=1):
    return f"{case}-{D}-{key}-{r}"


def log(tag):
    return DATA / "runs" / f"{tag}.json.gz"


def grade(tag):
    return DATA / "scores" / f"{tag}.json.gz"


def path(case):
    s = source(case)
    return s if s.exists() else DATA / "inputs" / s.name


def plan():
    code = [HERE / f for f in ("design.py", "run.py", "worker.py")]
    code += [
        HERE.parent / (s + ".py")
        for s in (
            "adaptive_drive/adaptive",
            "adaptive_drive/worker",
            "adaptive_drive/projected",
            "noncommuting_drive/worker",
            "accumulation_control/lift",
            "accumulation_control/siip",
            "interacting_scaling/policy",
            "study_b_prepared_siip/solver",
        )
    ]
    return dict(
        checkpoint=BASE,
        parent="b94ba1e3cd0db2ee7fab7600dba27ba12b0210a3",
        options=OPTIONS,
        transfer=["tail1500", "published"],
        cg="overlap, legacy stopping and budget, no orbit",
        kick=0.001,
        limits_wall=LIMITS,
        rss_mib=2050,
        lift_stored_stop=256,
        threads=1,
        p=P,
        sizes=list(SIZES),
        depths=[5, 10, 20],
        testC=[5, 75, 100, 150],
        controls=["zero", "forty", "bulk", "cap32"],
        tighter_kick=0.0003,
        reserve="scan for breadth, normal or long for coverage, bench for finalists and historical timing. Mark stops and all extensions. Repeat important passing pairs 3x alternating. No continuation from snapshots.",
        selection="Both V for N9 D75; extend both to first deeper candidate with final omitted lower >1% for both. Split and merged share groups. Expand settings as time permits.",
        hashes={str(f.relative_to(HERE.parent)): sha(f) for f in code},
    )
