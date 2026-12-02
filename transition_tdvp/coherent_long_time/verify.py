"""Cross-check the published root archives and benchmark tables without rerunning sweeps."""

import csv
import gzip
import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..coherent import spin_interval_xbasis
from .moment_export import load
from .moment_root import all_later, choose
from .replica import SpinClocks, spectral_moments

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_moment_exports():
    index = rows(RESULTS / "moment_paths.csv")
    folder = RESULTS / "moment_mpo"
    names = {row["file"] for row in index}
    check(
        names == {path.name for path in folder.glob("*.npz")}, "moment index coverage"
    )
    for row in index:
        path = folder / row["file"]
        passed = Decimal(row["signed_upper"]) <= Decimal(row["target"])
        check(row["target_met"] == str(passed), f"accuracy status in {path.name}")
        check(digest(path) == row["sha256"], path.name)
        cores = load(path)
        check(len(cores) == int(row["n"]), f"site count in {path.name}")
        check(
            max(core.shape[-1] for core in cores) == int(row["actual_bond"]), path.name
        )
        duration = sum(map(Fraction, row["steps"].split(",")))
        with np.load(path, allow_pickle=False) as archive:
            check(str(archive["basis"]) == "X", path.name)
            check(
                Fraction(str(archive["time"])) == duration == Fraction(row["time"]),
                path.name,
            )
            # Archive scalar is rounded outward to 12 places, CSV to 14 places.
            difference = Decimal(str(archive["signed_upper"])) - Decimal(
                row["signed_upper"]
            )
            check(0 <= difference < Decimal("1e-12"), path.name)

    # Expand only the eight-site archive for an independent physical comparison.
    case = next(row for row in index if int(row["n"]) == 8)
    cores = load(folder / case["file"])
    amplitudes = cores[0][0]
    for core in cores[1:]:
        amplitudes = np.tensordot(amplitudes, core, axes=([-1], [0]))
    n = len(cores)
    interleaved = amplitudes.reshape((2,) * (2 * n))
    axes = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    numerical = interleaved.transpose(axes).reshape(2**n, 2**n)
    physical = spin_interval_xbasis(n, float(Fraction(case["time"])))
    spectrum, vectors = np.linalg.eigh(physical)
    exact_root = (vectors * np.sqrt(np.maximum(0.0, spectrum))) @ vectors.T
    error = float(np.linalg.norm(numerical - exact_root))
    check(error <= float(case["signed_upper"]), "eight-site signed error")

    # Regenerate the 4,096-site cubic export from its clocks and compare its bytes.
    from .moment_export import export

    large = next(row for row in index if row["file"] == "n4096_t2_adaptive.npz")
    proposal, _ = choose(SpinClocks(4096, Fraction(2)), 0.0001, max_nodes=2)
    rebuilt, bound, _ = export(proposal)
    archived = load(folder / large["file"])
    for site in (0, 1, -1):
        np.testing.assert_array_equal(rebuilt[site], archived[site])
    check(bound <= Fraction(large["signed_upper"]), "4,096-site stored bound")
    return {
        "archive_hashes": len(index),
        "dense_n8_signed_error": error,
        "reproduced_n4096_bound": large["signed_upper"],
    }


def verify_windows():
    table = rows(RESULTS / "late_windows.csv")
    for row in table:
        check(Decimal(row["upper"]) <= Decimal(row["target"]), str(row))
    selected = [
        row for row in table if row["n"] == "4096" and row["target"] == "0.0001"
    ]
    for row in selected:
        degree = int(row["degree"])
        time = Fraction(row["first_passing_grid_time"])
        step = Fraction(row["grid_spacing"])
        for at, expected in ((time, True), (time - step, False)):
            state = SpinClocks(4096, at)
            _, moments = spectral_moments(state, 8)
            passes = all_later(state, moments, degree) <= Fraction(row["target"])
            check(passes == expected, f"threshold at {at} for degree {degree}")
    return {"windows": len(table), "replayed_grid_crossings": len(selected)}


def verify_galerkin_continuations():
    cases = []
    for path in sorted((RESULTS / "bridge").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            trial = json.load(stream)
        rows = trial["rows"]
        stored = [row for row in rows if row["kind"] in ("opening", "accepted")]
        if not stored:
            check(rows[-1]["kind"] == "failed", path.name)
            continue
        case = trial["case"]
        by_time = {row["t"]: row for row in stored}
        for old, new in zip(stored, stored[1:]):
            check(
                new["t"] > old["t"] and np.isclose(new["t"] - old["t"], new["h"]),
                path.name,
            )
        for row in stored:
            check(row["lower"] > 0 and row["cp_bound"] >= 0, path.name)
        for score in trial["scores"]:
            record = by_time[score["t"]]
            if "cp" in score:
                check(score["cp"] <= record["cp_bound"] + 1e-9, path.name)
            if "s125_scaled_density" in score:
                check(
                    score["s125_scaled_density"]
                    <= record.get(
                        "scaled_density_accum", record.get("seed_scaled_density")
                    )
                    + 1e-9,
                    path.name,
                )
        if rows[-1]["kind"] == "completed":
            check(stored[-1]["t"] == case["stop"], path.name)
        cases.append(
            dict(
                file=path.name,
                status=rows[-1]["kind"],
                steps=len(stored) - 1,
                last_time=stored[-1]["t"],
                peak_upper=max(row["cp_bound"] for row in stored),
            )
        )
    check(
        any(case["status"] == "completed" and case["steps"] >= 40 for case in cases),
        "bridge trajectories",
    )
    folder = RESULTS / "bridge"
    receipts = sorted(folder.glob("*.receipt.json"))
    for receipt_path in receipts:
        receipt = json.loads(receipt_path.read_text())
        check(digest(folder / receipt["file"]) == receipt["sha256"], receipt["file"])
        check(
            digest(folder / receipt["journal"]) == receipt["journal_sha256"],
            receipt["journal"],
        )
        with np.load(folder / receipt["file"], allow_pickle=False) as root:
            n = int(root["n"])
            check("opening_0" in root and f"terminal_{n - 1}" in root, receipt["file"])
    check(len(receipts) >= 2, "missing replays for the spatial Galerkin roots")
    return {"cases": cases, "verified_root_archives": len(receipts)}


def main():
    pump = RESULTS / "pump"
    pump_audit = json.loads((pump / "verification.json").read_text())
    for name, expected in pump_audit["files_sha256"].items():
        check(digest(pump / name) == expected, name)
    tdvp = json.loads((HERE / "tdvp_results/audit.json").read_text())
    table = rows(HERE / "tdvp_results/summary.csv")
    check(tdvp["passed"] and tdvp["counts"]["cases"] == len(table), "TDVP table")
    for row in table:
        check((HERE / "tdvp_results" / row["run"]).is_file(), row["run"])
    spin = json.loads((RESULTS / "spin_checks.json").read_text())
    check(spin["error_violations_above_1e_10"] == 0, "Gram and signed root comparisons")
    check(len(rows(RESULTS / "spin_summary.csv")) == spin["runs"], "spin trial table")
    evidence = {
        "moment_exports": verify_moment_exports(),
        "future_bounds": verify_windows(),
        "pump_file_hashes": len(pump_audit["files_sha256"]),
        "pump_replayed_steps": pump_audit["modal_steps"],
        "pump_outward_steps": pump_audit["modal_steps_outward_checked"],
        "tdvp": tdvp["counts"],
        "polynomial_opening_tdvp": verify_galerkin_continuations(),
        "spin": spin,
    }
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
