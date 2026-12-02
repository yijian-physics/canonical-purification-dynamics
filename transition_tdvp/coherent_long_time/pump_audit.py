"""Validate saved pump checkpoints, physical tensors, small-chain controls and budgets."""

import hashlib
import json
from decimal import Decimal
from functools import lru_cache
import numpy as np

from factor_tdvp.tangent_solver import matrix, tn
from ..coherent import make_fermion
from .pump import PumpRoot
from .pump_enclosure import step_upper, add_upper, hole_upper
from .pump_holes import core_digest
from .pump_runs import OUT, archived
from .pump_schmidt import schmidt_mpo


def load_mpo(path):
    """Load physical paired-site binary tensors; tn.norm canonicalizes before scoring."""
    with np.load(path) as f:
        x = tn.MPS(len(f.files))
        x.tensors = [f[f"x{i}"] for i in range(x.n)]
    x.center = x.n - 1
    x.max_bond = x.bond_dimension()
    return x


def read(name):
    return list(map(json.loads, (OUT / (name + ".jsonl")).read_text().splitlines()))


@lru_cache(maxsize=16)
def _dense_cut_spectra(n, time):
    physical = make_fermion(n).reference_root(time)
    paired = tn.to_interleaved(physical, n)
    return [
        np.linalg.svd(paired.reshape(4**cut, -1), compute_uv=False)
        for cut in range(1, n)
    ]


def main():
    rows = read("modal")
    checked = passed = 0
    for n in sorted({r["n"] for r in rows}):
        with np.load(OUT / f"n{n}_modal.npz") as f:
            times = f["t"]
            a = f["empty"]
            b = f["filled"]
            assert times[0] == 0.0 and np.all(np.diff(times) > 0)
            assert np.all(a[0] == 1) and np.all(b[0] == 0)
            cases = [r for r in rows if r["n"] == n]
            assert len(cases) == len(times) - 1
            running = Decimal(0)
            for j, row in enumerate(cases):
                assert row["t"] == times[j + 1] and row["dt"] == times[j + 1] - times[j]
                old = PumpRoot(a[j], b[j])
                new = PumpRoot(a[j + 1], b[j + 1])
                replay = old.advance(row["dt"])
                np.testing.assert_array_equal(replay.empty, new.empty)
                np.testing.assert_array_equal(replay.filled, new.filled)
                checked += 1
                if row["step_upper"] is not None:
                    bound = step_upper(old, new, row["dt"])
                    assert bound <= Decimal(row["step_upper"])
                    running = add_upper(running, bound)
                    assert running <= Decimal(row["path_upper"])
                    passed += 1
    small = [r for r in read("schmidt") if "actual_signed" in r]
    lower_discrepancies = []
    for row in small:
        exact_cuts = _dense_cut_spectra(row["n"], row["t"])
        dense_floor = max(np.linalg.norm(v[row["cap"] :]) for v in exact_cuts)
        lower_discrepancies.append(abs(row["cut_lower"] - dense_floor))
        assert (
            row["cut_lower"] - 3e-12
            <= row["actual_signed"]
            <= row["signed_export_upper"] + 3e-12
        )
    assert max(lower_discrepancies) < 3e-12
    phys8 = load_mpo(OUT / "n8_T8_physical.npz")
    row8 = next(r for r in small if r["n"] == 8 and r["t"] == 8.0 and r["cap"] == 32)
    err8 = np.linalg.norm(matrix(phys8) - make_fermion(8).reference_root(8.0))
    assert abs(err8 - row8["actual_signed"]) < 3e-12
    phys32 = load_mpo(OUT / "n32_T8_physical.npz")
    regenerated, report = schmidt_mpo(archived(32, 8.0), 128)
    replay_difference = tn.distance(phys32, regenerated)
    assert replay_difference < 3e-12
    phys1024 = load_mpo(OUT / "n1024_T1048576_physical.npz")
    spec = next(r for r in read("holes") if r["n"] == 1024 and r["t"] == 1024**2)
    late_receipt = hole_upper(archived(1024, 1024.0**2), spec["target"], spec, phys1024)
    assert late_receipt["export_upper"] == spec["export_upper"]
    result = dict(
        modal_steps=checked,
        modal_steps_outward_checked=passed,
        n8_saved_physical_dense_error=float(err8),
        dense_schmidt_checks=len(small),
        max_dense_cross_block_lower_discrepancy=max(lower_discrepancies),
        maximum_excess_over_schmidt_bound=max(
            (r["actual_signed"] - r["signed_export_upper"] for r in small), default=0
        ),
        n32_physical_rebuild_distance=replay_difference,
        n32_cut_bound=report["signed_export_upper"],
        n1024_physical_core_sha256=core_digest(phys1024),
        n1024_export_upper=late_receipt["export_upper"],
        files_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.iterdir())
            if p.is_file() and p.suffix in (".jsonl", ".npz")
        },
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{checked} modal steps, {passed} outward step enclosures, {len(small)} dense spatial comparisons"
    )


if __name__ == "__main__":
    main()
