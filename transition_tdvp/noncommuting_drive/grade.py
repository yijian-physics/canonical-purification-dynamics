"""Offline signed all-sector distances and one-kick compression audits."""

import sys
import time

import numpy as np
from scipy import sparse

from ..multilayer_scaling.config import read, save
from ..multilayer_scaling.driven import matrix, ROOT_RADIUS
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import digest, load
from .protocol import N, DATA, ORDER, METHODS, decode, log, snap, source, sha
from .reference import path, rootfile
from .worker import paired


def principal(c, i):
    """Reconstruct the full root including the odd sector of zeros."""
    doc = read(path(c))
    key = doc["rows"][i - 1] if i else doc["initial"]
    f = rootfile(c, i)
    assert sha(f) == key["root_sha256"]
    a = np.zeros((2**N, 2**N), complex)
    idx = [j for j in range(2**N) if bin(j).count("1") % 2 == 0]
    a[np.ix_(idx, idx)] = np.load(f, allow_pickle=False)
    return a


def score(y, root):
    a = matrix(y)
    raw = float(np.linalg.norm(a - root))
    return dict(
        **assess(raw, ROOT_RADIUS),
        norm=float(np.linalg.norm(a)),
        skew=float(np.linalg.norm(a - a.conj().T)),
        digest=digest(y),
    )


def kick_audit(e, prev, post, target, raw, prior, info, method):
    """Independent dense conjugation, and a common capped split on this same input."""
    j, U = e["j"], decode(e["U"])
    G = sparse.kron(sparse.kron(sparse.eye(2**j), U), sparse.eye(2 ** (N - j - 3)), format="csr")
    exact = G @ matrix(prev) @ G.getH()
    propagated = float(np.linalg.norm(exact - target))
    assert abs(propagated - prior) < ROOT_RADIUS
    shift = float(np.linalg.norm(matrix(post) - exact))
    expected = float(
        np.hypot(
            np.sqrt(info["discard"]),
            np.linalg.norm(exact) - np.sqrt(max(0, np.linalg.norm(exact) ** 2 - info["discard"])),
        )
    )
    if method == "lift":
        expected = info["displacement"]
    assert abs(shift - expected) < 1e-9
    match, meta = paired(prev, j, U, 3e-5, 32)
    trial = matrix(match)
    return dict(
        pre=prior,
        post=raw,
        exact=propagated,
        delta=raw - prior,
        implementation_shift=shift,
        split_prediction=expected,
        discard=info["discard"],
        matched_error=float(np.linalg.norm(trial - target)),
        matched_shift=float(np.linalg.norm(trial - exact)),
        matched_discard=meta["discard"],
        matched_distance_to_output=float(np.linalg.norm(trial - matrix(post))),
        matched_bond=max(a.shape[-1] for a in match),
    )


def scored(tag):
    return DATA / "scores" / (tag + ".json.gz")


def grade(c, m, tag=None, start=0, src=None):
    tag = tag or c + "-" + m
    r = read(log(tag))
    assert r["stop"] != "interrupted"
    cfg = read(DATA / "plan.json")["configs"][c]
    y = load(src or source(c))
    assert digest(y) == r["input"]
    target = principal(c, start)
    common = score(y, target)
    assert common["point"] == "pass"
    prev = load(snap(tag, 0))
    assert digest(prev) == r["entered"]
    rows = [dict(event=0, **score(prev, target))]
    del target
    for a in r["calls"]:
        if "output" not in a:
            continue
        i = a["event"]
        e = cfg["events"][i - 1]
        assert a["input"] == digest(prev)
        post = load(snap(tag, i))
        assert a["output"] == digest(post)
        target = principal(c, i)
        row = dict(event=i, **score(post, target))
        if a["op"] == "kick":
            row["audit"] = kick_audit(
                e, prev, post, target, row["raw"], rows[-1]["raw"], a["info"], m
            )
        del target
        rows.append(row)
        prev = post
    save(
        scored(tag),
        dict(input=common, rows=rows, start=start, case=c, method=m, source_log=sha(log(tag))),
    )
    print(
        tag,
        len(rows) - 1,
        "peak %",
        round(max(x["upper"] for x in rows) * 100, 5),
        "first",
        next((x["event"] for x in rows if x["point"] != "pass"), None),
        flush=True,
    )


if __name__ == "__main__":
    wait = "watch" in sys.argv
    pending = [(c, m) for c in ORDER for m in METHODS if not scored(c + "-" + m).exists()]
    while pending:
        for c, m in pending.copy():
            f = log(c + "-" + m)
            if wait and (
                not path(c).exists() or not f.exists() or read(f)["stop"] == "interrupted"
            ):
                continue
            grade(c, m)
            pending.remove((c, m))
        if wait and pending:
            time.sleep(2)
