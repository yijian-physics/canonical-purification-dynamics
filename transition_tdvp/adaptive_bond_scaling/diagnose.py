"""Offline counterfactuals only. No state from this script reenters a trajectory."""

import numpy as np

from ..adaptive_drive.floor import optimum, unfold
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.worker import digest, load
from ..noncommuting_drive.protocol import decode
from ..noncommuting_drive.worker import paired
from .design import DATA, WORK, design, grade, log, name, read, roots, save
from .score import dense


def even(case, i):
    return np.load(roots(case) / f"{i}.npy")


def full(case, i):
    a = even(case, i)
    x = np.arange(len(a))
    idx = np.sort(x ^ (x << 1))
    z = np.zeros((2 * len(a),) * 2, complex)
    z[np.ix_(idx, idx)] = a
    return z


def snapshot(t, i):
    a = load(WORK / "snap" / t / f"{i}.npz")
    assert digest(a) == read(grade(t))["states"][i + 1]["digest"]
    return a


def cap():
    case = "11dweak"
    t = name(case, 5, "tail1500")
    y = snapshot(t, 11)
    e = design(case)[-1][11]
    assert e["op"] == "kick"
    rows = []
    for b in (32, 48, 64, 80, 96, 128, 1024):
        z, diag = paired(y, e["j"], decode(e["U"]), 0.001, b)
        rows.append(
            dict(
                cap=b,
                event=12,
                input=digest(y),
                discard=diag["discard"],
                raw=dense(z, even(case, 12)),
            )
        )
    return rows


def isolate(case, D):
    t = name(case, D, "tail1500")
    r = read(log(t))
    samples = read(grade(t))["states"]
    i = next(x["event"] for x in samples if x["point"] == "miss")
    event = r["calls"][i - 1]
    s = event["info"]
    assert event["op"] == "bath"
    l, w = s["left"], s["width"]
    x = full(case, i - 1)
    z = matrix(snapshot(t, i - 1))
    target = full(case, i)
    post = matrix(snapshot(t, i))

    def best(source):
        d, _, gap = optimum(unfold(source, l, w), unfold(target, l, w))
        assert gap < 1e-10
        return d

    exact = best(x)
    prior = best(z)
    e0 = float(np.linalg.norm(x - z))
    e1 = float(np.linalg.norm(target - post))
    delta = s["displacement"]
    assert abs(e1 - samples[i + 1]["raw"]) < 1e-10 and abs(prior - exact) <= e0 + 1e-9
    assert e1 + delta >= prior - 1e-9
    return dict(
        case=case,
        D=D,
        event=i,
        width=w,
        left=l,
        pre=e0,
        post=e1,
        exact_input_floor=exact,
        incoming_floor=prior,
        split_shift=delta,
        fit_excess_lower=max(0, e1 - delta - prior),
        movement=s["movement"],
        root_step=float(np.linalg.norm(x - target)),
        kick_shift_sum=sum(a["info"]["displacement"] for a in r["calls"][:i] if a["op"] == "kick"),
        bath_shift_sum=sum(a["info"]["displacement"] for a in r["calls"][:i] if a["op"] == "bath"),
    )


def endpoints(c):
    a, b = "9" + c + "merged", "9" + c + "split"
    out = []
    for i in range(1, 25):
        j = 16 * (i - i // 5) + i // 5
        out.append(
            dict(case=b, merged=i, split=j, root_gap=float(np.linalg.norm(even(a, i) - even(b, j))))
        )
    assert max(x["root_gap"] for x in out) < 4e-7
    return out


if __name__ == "__main__":
    save(
        DATA / "diagnostics.json",
        dict(
            caps=cap(),
            groups=endpoints("b") + endpoints("d"),
            failures=[
                isolate("9" + c + s, 75 if s == "uniform" else 5)
                for c in "bd"
                for s in ("uniform", "merged", "split", "half")
            ],
        ),
    )
