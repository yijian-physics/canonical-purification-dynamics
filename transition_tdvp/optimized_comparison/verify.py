"""Cross-check the published physical trajectories, signed references and performance tables."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
import numpy as np
from .comparison import DATA, read
from factor_tdvp.tangent_solver import matrix
from ..coherent import make_fermion
from ..root_only_certified.coherent_algebra import dark_creation, white_test
from ..root_only_certified.coherent_certify import restore
from ..root_only_certified.coherent_native import Config, OUT
from ..root_only_certified.coherent_opening import gaussian_open
from ..root_only_certified.coherent_switch import open_dark
from ..root_only_certified.ring_native import fetch
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ring():
    counts = Counter()
    largest = 0.0
    for path in sorted((DATA / "ring").glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        if "parent" in q:
            parent = path.with_name(q["parent"])
            with gzip.open(parent, "rt") as f:
                prefix = json.load(f)
            saved = parent.with_name(parent.name[:-8] + ".npz")
            require(
                sha256(saved.read_bytes()).hexdigest() == q["parent_sha256"], path.name
            )
            require(
                q["records"][: len(prefix["records"])] == prefix["records"]
                and q["scored"][: len(prefix["scored"])] == prefix["scored"]
                and q["elapsed"] >= q["prefix_seconds"] == prefix["elapsed"],
                path.name,
            )
            counts["verified_continuations"] += 1
        c = q["case"]
        points = q["scored"]
        clock = [r["t"] for r in points]
        require(
            clock[0] == 0 and all(b > a for a, b in zip(clock, clock[1:])), path.name
        )
        require(
            abs(clock[-1] - q["reached"]) < 1e-9
            and len(clock) == 1 + sum(r["accepted"] for r in q["records"]),
            path.name,
        )
        require(
            all(0 <= r["lower"] <= r["upper"] <= 2.000001 for r in points), path.name
        )
        t = 0.0
        for r in q["records"]:
            if r["accepted"]:
                require(abs((r["t"] - t) - r["h"]) < 1e-9 and r["lower"] > 0, path.name)
                t = r["t"]
            else:
                require(abs(r["t"] - t) < 1e-9, path.name)
        if q["status"] == "complete":
            require(abs(c["T"] - t) < 1e-8, path.name)
        with np.load(path.with_name(path.name[:-8] + ".npz")) as data:
            times = data["times"].tolist()
            ids = data["indices"].tolist()
            require(times == [clock[i] for i in ids], path.name)
            if c["n"] <= 10:
                for i in set([0, len(ids) // 2, len(ids) - 1]):
                    x = vector(fetch(data, ids[i], c["n"]))
                    require(abs(np.linalg.norm(x) - 1) < 2e-9, path.name)
                    require(
                        np.linalg.norm(
                            x[[j for j in range(len(x)) if bin(j).count("1") % 2 == 0]]
                        )
                        == 0.0,
                        path.name,
                    )
                if c["group"] in ("timing", "frontier") and c["repeat"] == 0:
                    p = next(references(c["n"], c["alpha"], "uniform", [times[-1]]))
                    actual = np.linalg.norm(
                        vector(fetch(data, ids[-1], c["n"])) - np.sqrt(p)
                    )
                    diff = abs(actual - points[-1]["upper"])
                    largest = max(diff, largest)
                    require(diff < 1e-8, path.name)
                    counts["rescored_terminal"] += 1
            counts["saved_roots"] += len(ids)
        counts["runs"] += 1
        counts[q["status"]] += 1
        counts["accepted_steps"] += len(clock) - 1
    certs = read(DATA / "ring_certificates.csv")
    by = defaultdict(list)
    for r in certs:
        by[r["case"]].append(r)
    for name, cert in by.items():
        with gzip.open(DATA / "ring" / name, "rt") as f:
            q = json.load(f)
        require(len(q["scored"]) == len(cert), name)
        for z, r in zip(q["scored"], cert):
            require(
                abs(z["t"] - float(r["t"])) < 1e-9
                and z["lower"] <= float(r["root_upper"]) + 1e-9,
                name,
            )
    return dict(
        **counts,
        rational_checkpoints=len(certs),
        rational_paths=len(by),
        max_direct_replay_delta=largest,
    )


def switch_dark_orbital(t=0.02, h=0.01):
    """Rescore both stored sign choices when a formerly empty physical orbital is pumped."""
    results = []
    for arm in ("S-PCG", "S-II-P"):
        cfg = Config(model="fermion", arm=arm)
        _, witness, support, _ = gaussian_open(cfg.n, cfg.seed, cfg.chi, cfg.work)
        with np.load(OUT / (cfg.id + ".npz")) as archive:
            i = np.flatnonzero(abs(archive["t"] - t) < 1e-12).item()
            for j in range(1, i + 1):
                x = restore(archive, j, cfg.n)
                witness, signed = white_test(x, witness, support, max_updates=15)
                require(signed["ok"], arm)
        right, wrong, metrics = open_dark(x, h, cfg.chi, witness)
        a, b = matrix(right), matrix(wrong)
        # The switched one-orbital channel maps the old and gained states onto orthogonal ranges.
        old = make_fermion(cfg.n).reference_root(t)
        d = matrix(dark_creation(cfg.n))
        p = -np.expm1(-h)
        reference = np.sqrt(1 - p) * old + np.sqrt(p) * (d @ old @ d.conj().T)
        results.append(
            dict(
                arm=arm,
                t=t,
                h=h,
                branch=metrics["branch"],
                incoming_rank=int(np.linalg.matrix_rank(matrix(x), tol=1e-10)),
                new_rank=int(np.linalg.matrix_rank(a, tol=1e-10)),
                signed_error=float(np.linalg.norm(a - reference)),
                negative_branch_error=float(np.linalg.norm(b - reference)),
                squared_branch_difference=float(np.linalg.norm(a @ a - b @ b)),
            )
        )
    return results


def main():
    rows = read(DATA / "trajectories.csv")
    allcases = {r["case"]: r for r in rows}
    require(len(allcases) == len(rows), "nonunique study case id")
    for r in rows:
        for metric in ("peak", "end"):
            low = float(r[metric + "_lo"])
            hi = float(r[metric + "_hi"])
            require(0 <= low <= hi + 2e-12 and np.isfinite(hi), r["case"])
        if r["status"] == "complete":
            require(abs(float(r["horizon"]) - float(r["reached"])) < 1e-8, r["case"])
    limits = read(DATA / "matched_accuracy.csv")
    for l in limits:
        if l["case"]:
            r = allcases[l["case"]]
            key = "peak_hi" if l["stat"] == "path" else "end_hi"
            require(
                r["status"] == "complete"
                and (
                    float(r[key]) <= float(l["epsilon"]) + 1e-12
                    or r["cert"]
                    and float(r["cert"]) <= float(l["epsilon"])
                ),
                l["case"],
            )
    for l in read(DATA / "matched_budget.csv"):
        if l["case"]:
            r = allcases[l["case"]]
            require(
                r["status"] == "complete"
                and float(r["seconds"]) <= int(l["seconds_limit"])
                and float(r["rss"]) <= int(l["rss_limit_mib"]),
                l["case"],
            )
    for l in read(DATA / "mesh_validation.csv"):
        cases = [allcases[k] for k in l["cases"].split()]
        signatures = {r["accepted_grid"] for r in cases}
        require(
            all(r["status"] == "complete" and r["family"] == l["family"] for r in cases)
            and len(signatures) == int(l["distinct_accepted_grids"])
            and any(
                float(a["mesh"]) * 1.3 <= float(b["mesh"])
                and a["accepted_grid"] != b["accepted_grid"]
                for a in cases
                for b in cases
            ),
            l["family"],
        )
    checked = ring()
    branches = switch_dark_orbital()
    for z in branches:
        require(
            z["squared_branch_difference"] < 2e-14
            and z["signed_error"] < 6e-4
            and z["negative_branch_error"] > 0.19
            and z["incoming_rank"] < z["new_rank"]
            and z["branch"]["ok"],
            z["arm"],
        )
    result = dict(
        branch_replays=branches,
        cases=len(rows),
        status=dict(Counter(r["status"] or "censored" for r in rows)),
        by_model=dict(Counter(r["model"] for r in rows)),
        ring=checked,
        exact_diagonal_controls=len(read(DATA / "sector_summary.csv")),
        matched_physical_settings=len(read(DATA / "paired_settings.csv")),
        accuracy_rows=len(limits),
        budget_rows=len(read(DATA / "matched_budget.csv")),
        validation_rows=len(read(DATA / "mesh_validation.csv")),
        frozen_comparisons=len(read(DATA / "frozen_forces.csv")),
        frozen_ring_comparisons=len(read(DATA / "ring_frozen.csv")),
        passed=True,
    )
    (DATA / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
