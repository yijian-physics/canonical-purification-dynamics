"""Reuse only the matching five-sweep, late-preparation archival controls.

The two earlier studies used the same physical observers. Agreement between
them checks extraction and reproducibility, not independent physical accuracy.
"""

import csv
import gzip
import json

from ..cmi_loss_views.measurements import LARGE, SMALL, classify, grade, require
from .protocol import HERE, ROOT, T, sha

MULTI = HERE.parent / "multilayer_scaling"
ACC = HERE.parent / "accumulation_control"
# Pin both complete distribution manifests at the reviewed base.
DIGESTS = {
    MULTI: "9631ff43c49b4c04fe20b2e4c4d352d85efd5ffb4d47c6c016909ed6a13a5ff7",
    ACC: "287b416c2ac7b4de05c202f932616f146ecaf2e35f301397b2eda1245b38b88b",
}
CONTROLS = ("low11b-1", "low11d-1", "r11b", "r11d", "z11b", "z11d")


def verify_archives():
    """Check the archived inputs, observers, code, runs and scores in place."""
    counts = {}
    for folder, expected in DIGESTS.items():
        path = folder / "distribution.sha256"
        require(sha(path) == expected, f"Manifest changed in {folder.name}")
        lines = path.read_text().splitlines()
        for line in lines:
            digest, name = line.split("  ")
            require(sha(ROOT / name) == digest, f"Baseline changed in {name}")
        counts[folder.name] = len(lines)
    return counts


def _read(path):
    with gzip.open(path, "rt") as f:
        doc = json.load(f)
    require(doc["stop"] == "complete", f"Incomplete archive {path}")
    return doc


def _agenda(p, driven):
    # In the old logs each on-site rotation opens the following layer.
    yield 0, 0, 0, -1, "input", 0.0
    for layer in range(1, 6):
        offset = 5 * (layer - 1)
        if driven and layer > 1:
            yield layer, 0, offset, -1, "rotate", 0.0
        for i, j in enumerate(range(0, 9, 2), 1):
            yield layer, i, offset + i, j, "xx", p


def _check_scores(name, arm, summary, digest, expected, original):
    """Check logged operations and recompute guarded peaks including conversion."""
    source = summary["source"]
    log = _read(ACC / "runs" / f"{source}-{arm}-1.gz")
    scores = _read(ACC / "scores" / f"{source}.gz")
    require(log["input"] == digest and log["M"] == 25, source)
    require(log["method"] == arm and (arm != "local" or not log["opts"]), source)
    require(len(scores["rows"]) == len(log["calls"]) + 1 == len(expected), source)
    require(scores["observer"] == original["observer"], source)
    require(len(original["rows"]) >= len(expected), source)
    peak = 0.0
    ends = {}
    for i, (r, target) in enumerate(zip(scores["rows"], expected)):
        base = original["rows"][i]
        layer, index, k, j, op, q = target
        fields = {"event": i, "layer": layer, "index": index, "k": k, "j": j}
        require(
            fields.items() <= base.items() and base["kind"] == ("map" if op == "xx" else op), name
        )
        fields.update(op=op, q=q)
        require(fields.items() <= r.items(), source)
        if i:
            call = log["calls"][i - 1]
            require(fields.items() <= call.items() and "output" in call, source)
            if op == "xx" and arm == "projected":
                # The seed comparison reuses the default large-exposure branch.
                require(call["backend"] == "midpoint", source)
                require(
                    log["opts"] == {"stopping": "legacy", "budget": "legacy"}
                    or (not log["opts"] and not call["info"]["small_exposure"]),
                    source,
                )
            for w in (4, 6):
                x, e = f"L{w}", f"e{w}"
                require(abs(r[x] - base[x]) <= r[e] + base[e], f"{source}/{i} disjoint losses")
        for point in [scores["input"], r[arm]] if i == 0 else [r[arm]]:
            bounds = grade(point["raw"], point["radius"])
            require(bounds == (point["lower"], point["upper"], point["point"]), source)
            peak = max(peak, point["upper"])
        if index == 5:
            ends[layer] = peak
        elif op == "rotate":
            # For this comparison, count each rotation at the end of the sweep it follows.
            ends[layer - 1] = peak
    require(peak == float(summary["guarded"]) and int(summary["maps"]) == 25, source)
    return scores["rows"], ends


def rows():
    """One signed bath maximum per width and layer. Rz rotates the even sites."""
    verify_archives()
    manifest = json.loads((MULTI / "manifest.json").read_text())
    jobs = json.loads((ACC / "plan.json").read_text())["jobs"]
    with (ACC / "comparison.csv").open(newline="") as f:
        comparison = {(r["run"], r["method"]): r for r in csv.DictReader(f)}
    result = []
    for case in CONTROLS:
        src = "11b" if "11b" in case else "11d"
        v = 0.0 if src == "11b" else 0.5
        p = 2e-6 if case.startswith("low") else 0.5
        driven = case.startswith("z")
        params = {"n": 11, "v": v, "t": T, "source": src, "q": p}
        old = manifest["runs"][case]
        require(
            params.items() <= old.items() and old["drive"] == driven and old["depth"] >= 5, case
        )
        require(dict(**params, depth=5, M=25).items() <= jobs[case].items(), case)
        primary = _read(MULTI / "scores" / f"{case}.gz")
        args = manifest["inputs"][src]["hash"], list(_agenda(p, driven)), primary
        seed = comparison[case, "seed"]
        events, lift = _check_scores(case, "local", comparison[case, "local"], *args)
        _, siip = _check_scores(case, "projected", seed, *args)
        for w in (4, 6):
            x, e = f"L{w}", f"e{w}"
            for layer in range(1, 6):
                bath = [r for r in events if r["layer"] == layer and r["op"] == "xx"]
                limits = classify(bath, w)
                low, high = limits[f"lower{w}"], limits[f"upper{w}"]
                peak = max(bath, key=lambda r: r[x])
                possible = [str(r["j"]) for r in bath if r[x] + r[e] >= low]
                result.append(
                    {
                        "case": case,
                        "v": v,
                        "p": p,
                        "drive": "Rz" if driven else "none",
                        "width": w,
                        "layer": layer,
                        "maximum": peak[x],
                        "j": peak["j"],
                        "radius": peak[e],
                        "possible_j": "|".join(possible),
                        "lower": low,
                        "upper": high,
                        "large_count": sum(r[x] - r[e] >= LARGE for r in bath),
                        "small": high <= SMALL,
                        "band": limits[f"band{w}"],
                        "lift_guarded": lift[layer],
                        "siip_guarded": siip[layer],
                        "siip_source": seed["source"],
                        "observer": primary["observer"],
                    }
                )
    return result
