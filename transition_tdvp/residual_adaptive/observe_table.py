"""Reference-only CMI table and original-output to merged-boundary correspondence."""

import csv
import math
import sys
from pathlib import Path

from ..adaptive_bond_scaling.design import DATA, design, hash_obj, read, ref
from .observe import _history
from .transfer import transfer

LOCAL = Path(__file__).resolve().parent / "data"


def _specs():
    frozen = DATA if (DATA / "plan.json").exists() else LOCAL
    plan = read(frozen / "plan.json")
    stream = read(frozen / "streaming_plan.json")
    assert stream == plan["stream"]
    specs = {(tag.rsplit("-", 1)[0], r["D"]): r for tag, r in plan["specs"].items()}
    for r in stream["tasks"].values():
        key = (r["case"], stream["D"])
        entry = {"schedule": r["schedule"], "baths": r["M"]}
        assert specs.setdefault(key, entry) == entry
    return specs


def _group(rows):
    """Only consecutive baths on the same two sites can form a bath group."""
    groups = []
    for r in rows:
        if (
            groups
            and r["op"] == "bath"
            and groups[-1][0]["op"] == "bath"
            and r["j"] == groups[-1][0]["j"]
        ):
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def _total(group, w):
    key = f"L{w}"
    r = group[-1]
    if len(group) == 1:
        return r[key]
    direct = group[0][f"cmi_before{w}"] - r[f"cmi_after{w}"]
    assert abs(direct - r["group_" + key]) < 1e-12
    assert abs(direct - sum(t[key] for t in group)) < 1e-10
    return direct


def _summary(case, depth, spec):
    if case == "transfer":
        y, events, _, rows = transfer()
        n, v, p = len(y).bit_length() - 1, None, events[0]["q"]
        signal = rows[-1]["z_signal"]
    else:
        n, v, p, events = design(case, depth)
        rows = []
        signal = None
        if ref(case).exists():
            doc = read(ref(case))
            source = design(case, doc["D"])[-1]
            assert hash_obj(source) == doc["schedule"]
            rows = doc["rows"][: len(events)]
            assert events[: len(rows)] == source[: len(rows)]
            if len(rows) == len(events):
                signal = _history(case)["rows"][len(rows)]["z_signal"]
    assert hash_obj(events) == spec["schedule"]
    assert len(events) == spec.get("events", len(events))
    assert sum(r["op"] == "bath" for r in events) == spec["baths"]
    for i, (r, e) in enumerate(zip(rows, events), 1):
        assert r["event"] == i and all(r[k] == x for k, x in e.items() if k != "U")
    bath = [r for r in rows if r["op"] == "bath"]
    kicks = [r for r in rows if r["op"] == "kick"]
    grouped = _group(rows)
    g = [a for a in grouped if a[0]["op"] == "bath"]
    complete = len(rows) == len(events)
    if complete:
        assert len(grouped) == spec.get("groups", len(grouped))
    status = "complete" if complete else ("partial" if rows else "missing")
    small = all(r[f"L{w}"] + r[f"e{w}"] <= 1e-4 for r in bath for w in (4, 6))
    out = {
        "case": case,
        "D": depth,
        "n": n,
        "v": v,
        "p": p,
        "status": status,
        "requested": len(events),
        "events": len(rows),
        "baths": len(bath),
        "kicks": len(kicks),
        "group_size": max(map(len, g), default=0),
        "groups": len(grouped),
        "small": small if complete else None,
        "omitted": rows[-1]["omitted"] if complete else None,
        "omit_radius": rows[-1]["omit_radius"] if complete else None,
        "z_signal": signal,
    }
    for w in (4, 6):
        key = f"L{w}"
        out[f"max_L{w}"] = max((r[key] for r in bath), default=None)
        out[f"max_group_L{w}"] = max(
            (_total(t, w) for t in g if len(t) == out["group_size"]), default=None
        )
        layers = sorted({r["layer"] for r in bath if r[key] >= 0.1})
        out[f"large_sweeps{w}"] = " ".join(map(str, layers))
        out[f"kick_min{w}"] = min((r[key] for r in kicks), default=None)
        out[f"kick_max{w}"] = max((r[key] for r in kicks), default=None)
    return out


def _boundaries(c):
    case = f"9{c}split"
    split = _group(read(ref(case))["rows"])
    merged = read(ref(f"9{c}merged"))["rows"]
    assert len(split) == len(merged) == 24
    for g, m in zip(split, merged):
        a, b = g[0], g[-1]
        assert all(b[k] == m[k] for k in ("op", "layer", "j"))
        assert len(g) == (1 if m["op"] == "kick" else 16)
        out = {
            "case": case,
            "layer": b["layer"],
            "op": b["op"],
            "j": b["j"],
            "merged_event": m["event"],
            "split_first": a["event"],
            "split_last": b["event"],
            "count": len(g),
            "split_omitted": b["omitted"],
            "merged_omitted": m["omitted"],
            "endpoint_density_gap": b.get("endpoint_density_gap"),
        }
        for w in (4, 6):
            key = f"L{w}"
            out[f"split_max_{key}"] = max(r[key] for r in g)
            out[f"split_group_{key}"] = _total(g, w)
            out[f"merged_{key}"] = m[key]
            out[f"gap_{key}"] = abs(m[key] - _total(g, w))
            assert out[f"gap_{key}"] < 1e-10
        yield out


def _table(path, rows, write):
    if write:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with path.open(newline="") as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == len(rows)
    for old, row in zip(saved, rows):
        assert list(old) == list(row)
        for k, v in row.items():
            if isinstance(v, float):
                assert math.isclose(v, float(old[k]), rel_tol=0, abs_tol=1e-11)
            else:
                assert (str(v) if v is not None else "") == old[k]


def tables(write):
    summary = [_summary(case, d, r) for (case, d), r in _specs().items()]
    _table(DATA / "cmi.csv", summary, write)
    _table(DATA / "observe_groups.csv", [r for c in "bd" for r in _boundaries(c)], write)
    print(
        "CMI schedules", len(summary), "complete", sum(r["status"] == "complete" for r in summary)
    )


if __name__ == "__main__":
    tables(sys.argv[1:] == ["write"])
