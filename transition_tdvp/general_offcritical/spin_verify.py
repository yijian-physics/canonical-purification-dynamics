"""Reconcile spin trajectory receipts and independently score their saved worst roots."""

import gzip
import json
from pathlib import Path

import numpy as np
from factor_tdvp.tangent_solver import tn
from ..offcritical_siip.spin_score import score
from .spin_study import OUT


def verify():
    cases = []
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            data = json.load(handle)
        summary, rows = data["summary"], data["rows"]
        accepted = [r for r in rows if r["accepted"]]
        clocks = [r["t"] for r in accepted]
        if clocks[0] != 0 or any(t1 >= t2 for t1, t2 in zip(clocks, clocks[1:])):
            raise ValueError(f"invalid accepted clocks in {path.name}")
        if any(("score" in r) != r["accepted"] for r in rows):
            raise ValueError(f"inconsistent signed score coverage in {path.name}")
        fresh = [s for r in rows for s in r.get("stages", []) if not s.get("reused")]
        peak = max(r["score"]["upper"] for r in accepted)
        if not (
            clocks[-1] == summary["reached"]
            and (clocks[-1] == summary["T"]) == summary["complete"]
            and summary["passed"] == (summary["complete"] and peak <= summary["target"])
            and summary["steps"] == len(clocks) - 1
            and summary["force_calls"] == len(fresh)
            and peak == summary["peak_upper"]
            and sum(s["matvecs"] for s in fresh) == summary["matvecs"]
            and sum(not s["converged"] for s in fresh) == summary["unconverged"]
        ):
            raise ValueError(f"inconsistent summary in {path.name}")
        with np.load(OUT / (summary["case"] + "_worst.npz")) as snap:
            n = summary["n"]
            x = tn.MPS(n, max_bond=summary["bond"])
            x.tensors = [snap[f"core{j}"] for j in range(n)]
            x.center = n - 1
            t = float(snap["t"])
        record = next(r for r in accepted if r["t"] == t)
        dense_limit = n if record["score"]["method"].startswith("independent") else 0
        value = score(x, t, summary["gamma"], dense_limit=dense_limit)
        if not np.isclose(value["upper"], peak, atol=5e-10, rtol=1e-8):
            raise ValueError(f"worst root score disagrees with {path.name}")
        cases.append(
            dict(
                case=summary["case"],
                accepted_receipts=len(clocks),
                t_worst=t,
                rescored_upper=float(value["upper"]),
            )
        )
    return dict(
        journals=len(cases),
        accepted_receipts=sum(r["accepted_receipts"] for r in cases),
        rescored_worst=len(cases),
        cases=cases,
    )


def verify_large():
    original = json.load(gzip.open(OUT / "window_n16.json.gz", "rt"))
    early = json.loads((OUT / "full_path_refined.json").read_text())
    late = json.loads((OUT / "full_path_T8.json").read_text())
    assert len(original["rows"]) == len(early["records"])
    for raw, replay in zip(original["rows"], early["records"]):
        assert raw["accepted"] == replay["accepted"] and raw["t"] == replay["t"]
        if raw["accepted"]:
            assert np.isclose(
                raw["score"]["upper"],
                replay["ordinary"]["upper"],
                atol=1e-11,
                rtol=1e-11,
            )
    for summary, records in (
        (early, early["records"]),
        (late["summary"], late["rows"]),
    ):
        accepted = [r for r in records if r["accepted"]]
        assert len(accepted) == summary["accepted_receipts"]
        assert all(a["t"] < b["t"] for a, b in zip(accepted, accepted[1:]))
        assert accepted[-1]["t"] == summary["T"] and summary["passed"]
        assert (
            summary["peak_upper"] == max(r["score"]["upper"] for r in accepted) <= 0.01
        )
        for r in accepted:
            assert 0 <= r["score"]["lower"] <= r["score"]["upper"]
            if "prefix_transfer" in r:
                transfer = r["prefix_transfer"]
                source = early["records"][transfer["row"]]
                assert (
                    r["t"] == source["t"]
                    and source["score"] == transfer["original_interval"]
                )
                assert r["score"]["upper"] == min(
                    r["ordinary"]["upper"],
                    source["score"]["upper"] + transfer["distance"],
                )
    with np.load(OUT / "full_path_window_states.npz") as cores:
        for i, r in enumerate(early["records"]):
            if "fine_reference" in r:
                t = r["t"]
                with np.load(OUT / f"window10_t{t}.npz") as data:
                    x = tn.MPS(16, max_bond=6)
                    q = tn.MPS(16, max_bond=20)
                    x.tensors = [cores[f"row{i}_core{j}"] for j in range(16)]
                    q.tensors = [data[f"core{j}"] for j in range(16)]
                    x.center = q.center = 15
                    estimate = tn.distance(x, q)
                    radius = float(
                        data["cut"]
                        + np.sqrt(2 * data["cut"] + data["density_trace_upper"])
                    )
                    assert np.isclose(
                        estimate + radius, r["score"]["upper"], atol=1e-12, rtol=1e-12
                    )
    with np.load(OUT / "full_path_T8_terminal.npz") as data:
        x = tn.MPS(16, max_bond=6)
        x.tensors = [data[f"core{j}"] for j in range(16)]
        x.center = 15
        terminal = score(x, float(data["t"]), 1.0, dense_limit=0)
    assert abs(terminal["upper"] - late["summary"]["terminal_upper"]) < 1e-12
    return dict(
        replay_receipts=early["accepted_receipts"],
        extension_receipts=late["summary"]["accepted_receipts"],
        transferred=late["summary"]["transferred"],
        max_transfer_distance=late["summary"]["max_transfer_distance"],
        terminal_rescored_upper=terminal["upper"],
        peak_upper=late["summary"]["peak_upper"],
    )


if __name__ == "__main__":
    audit = verify()
    (Path(OUT) / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print({k: v for k, v in audit.items() if k != "cases"})
    large = verify_large()
    (OUT / "verification_large.json").write_text(json.dumps(large, indent=2) + "\n")
    print(large)
