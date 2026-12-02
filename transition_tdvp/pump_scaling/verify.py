"""Reconcile pump journals and independently rescore worst/terminal snapshots.

Continuation audits check exact prefix preservation and cumulative physical and
observer costs. This tool never edits a numerical journal or reclassifies its
whole path from a more accurate single-checkpoint measurement.
"""

import argparse
import csv
import gzip
import json
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import tn
from ..unified_siip.adaptive import Config
from ..unified_siip.solver import SolverConfig
from .adapter import Adapter
from .numerics import Correction
from .representation import score, OUT


def load_journal(name):
    with gzip.open(OUT / (name + ".json.gz"), "rt") as stream:
        return json.load(stream)


def validate_configuration(adapter, config):
    # Dataclass validation catches invalid budgets without running a force.
    params = dict(adapter)
    params["correction"] = Correction(**params["correction"])
    Adapter(**params)
    cfg = dict(config)
    cfg["solver"] = SolverConfig(**cfg["solver"])
    Config(**cfg)


def check_close(actual, expected, where):
    if not np.isclose(actual, expected, rtol=2e-7, atol=2e-10):
        raise AssertionError((where, actual, expected))


def verify(rescore=True):
    begin = perf_counter()
    summaries = []
    snapshot_rows = []
    prefix_checks = 0
    accepted_count = 0
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        s, cfg, rows = data["summary"], data["config"], data["rows"]
        name = s["case"]
        if name + ".json.gz" != path.name:
            raise AssertionError((path, "case name mismatch"))
        validate_configuration(data["adapter"], cfg)
        assert data["adapter"]["n"] == s["n"]
        assert data["adapter"]["gamma"] == s["gamma"]
        accepted = [r for r in rows if r["accepted"]]
        clocks = [r["t"] for r in accepted]
        assert clocks and clocks[0] == 0 and np.all(np.diff(clocks) > 0), name
        assert clocks[-1] == s["reached"] and s["complete"] == (clocks[-1] == s["T"]), (
            name
        )
        assert s["steps"] == len(accepted) - 1, name
        assert s["peak_bond"] == max(r["bond"] for r in accepted), name
        assert s["rejected"] == sum(
            not r["accepted"] and "proposed" in r for r in rows
        ), name
        stages = [z for r in rows for z in r.get("stages", []) if not z.get("reused")]
        assert s["force_calls"] == len(stages), name
        assert s["matvecs"] == sum(z.get("matvecs", 0) for z in stages), name
        current = 0.0
        previous_seconds = -1.0
        for r in rows:
            assert (
                np.isfinite(r["seconds"]) and r["seconds"] >= previous_seconds - 1e-7
            ), name
            previous_seconds = r["seconds"]
            if r["accepted"]:
                current = r["t"]
                z = r["score"]
                assert np.isfinite(
                    [z["lower"], z["upper"], z["reference_radius"]]
                ).all(), name
                assert 0 <= z["lower"] <= z["upper"], name
                assert z["target"] == s["target"], name
                assert (
                    1 <= r["bond"] <= r.get("cap", cfg["max_cap"]) <= cfg["max_cap"]
                ), name
                if "proposed" in r:
                    check_close(
                        r["proposed"], current, (name, "proposed physical time")
                    )
            else:
                assert r["t"] == current, (name, "rejected state clock")
            assert 0 <= r["t"] <= s["T"], name
        check_close(
            max(r["score"]["lower"] for r in accepted),
            s["peak_lower"],
            (name, "lower peak"),
        )
        check_close(
            max(r["score"]["upper"] for r in accepted),
            s["peak_upper"],
            (name, "upper peak"),
        )
        check_close(
            accepted[-1]["score"]["upper"],
            s["terminal_upper"],
            (name, "terminal score"),
        )
        assert s["evolution_seconds"] >= max(r["seconds"] for r in rows) - 1e-6, name
        assert np.isfinite([s["evolution_seconds"], s["scoring_seconds"]]).all(), name
        assert min(s["evolution_seconds"], s["scoring_seconds"]) >= 0, name
        for continuation in data.get("continuations", []):
            old = load_journal(continuation["source"])
            length = len(old["rows"])
            assert rows[:length] == old["rows"], (name, "continuation prefix changed")
            assert continuation["from_time"] == old["summary"]["reached"], name
            assert continuation["restart_receipt"]["t"] == continuation["from_time"], (
                name
            )
            assert continuation["cold_force_restart"], name
            validate_configuration(
                continuation.get("adapter", data["adapter"]), continuation["config"]
            )
            assert s["evolution_seconds"] >= old["summary"]["evolution_seconds"], name
            assert s["scoring_seconds"] >= old["summary"]["scoring_seconds"], name
            if length < len(rows):
                assert rows[length]["seconds"] >= old["summary"]["evolution_seconds"], (
                    name
                )
            prefix_checks += 1
        for label in ("worst", "terminal"):
            snapshot = OUT / (name + "_" + label + ".npz")
            assert snapshot.exists(), (name, "missing " + label + " root")
            with np.load(snapshot) as packed:
                t, n = float(packed["t"]), int(packed["n"])
                cores = [packed[f"core{j}"].copy() for j in range(n)]
            assert n == s["n"] and all(np.isfinite(a).all() for a in cores), name
            assert cores[0].shape[0] == cores[-1].shape[-1] == 1, name
            assert all(a.ndim == 3 and a.shape[1] == 4 for a in cores), name
            assert all(a.shape[-1] == b.shape[0] for a, b in zip(cores, cores[1:])), (
                name
            )
            oldrow = next(r for r in accepted if r["t"] == t)
            if label == "worst":
                check_close(
                    oldrow["score"]["upper"], s["peak_upper"], (name, "worst snapshot")
                )
            else:
                assert t == s["reached"], name
            actual_bond = max(max(a.shape[0], a.shape[-1]) for a in cores)
            assert actual_bond == oldrow["bond"], name
            x = tn.MPS(n, max_bond=actual_bond)
            x.tensors = cores
            x.center = n - 1
            norm = float(tn.norm(x))
            check_close(norm, 1.0, (name, label, "root norm"))
            oldscore = oldrow["score"]
            out = dict(
                case=name,
                kind=label,
                n=n,
                gamma=s["gamma"],
                t=t,
                bond=actual_bond,
                norm=norm,
                recorded_lower=oldscore["lower"],
                recorded_upper=oldscore["upper"],
            )
            if rescore:
                reference_bond = oldscore["reference_bond"]
                observed = score(
                    x,
                    t,
                    s["gamma"],
                    target=s["target"],
                    initial_bond=reference_bond,
                    max_bond=reference_bond,
                )
                for key in ("lower", "upper", "reference_radius"):
                    check_close(observed[key], oldscore[key], (name, label, key))
                out.update(
                    rechecked_lower=observed["lower"],
                    rechecked_upper=observed["upper"],
                    reference_bond=reference_bond,
                    seconds=observed["reference_seconds"],
                )
            snapshot_rows.append(out)
        accepted_count += len(accepted)
        summaries.append(
            dict(
                case=name,
                complete=s["complete"],
                steps=s["steps"],
                evolution_seconds=s["evolution_seconds"],
                scoring_seconds=s["scoring_seconds"],
                peak_lower=s["peak_lower"],
                peak_upper=s["peak_upper"],
            )
        )
    result = dict(
        journals=len(summaries),
        completed=sum(s["complete"] for s in summaries),
        accepted_receipts=accepted_count,
        continuation_prefixes=prefix_checks,
        snapshots=len(snapshot_rows),
        rescored=rescore,
        seconds=perf_counter() - begin,
        cases=[s["case"] for s in summaries],
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    if snapshot_rows:
        with (OUT / "verification_snapshots.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(snapshot_rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(snapshot_rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-rescore", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(not args.no_rescore), indent=2))
