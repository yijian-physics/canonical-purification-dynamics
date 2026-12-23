"""Consistency checks on the published numerical ledgers."""

import csv
from collections import defaultdict

import pytest

from .study import OUT


def read(name):
    with (OUT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


@pytest.mark.parametrize("name,count", [("locality", 3000), ("seeded_locality", 375),
                                         ("pair_locality", 375)])
def test_information_bounds(name, count):
    data = read(name)
    assert len(data) == count
    for row in data:
        info, loss, plane, polar, optimum = [
            float(row[k]) for k in ("triple_cmi", "loss", "plane", "polar", "best_frozen_buffer")]
        assert -1e-14 <= loss <= info + 1e-14
        assert plane**2 <= 4 * info + 1e-14
        assert polar**2 <= 2 * loss + 1e-14
        assert optimum**2 <= min(plane, polar)**2 + 1e-14
        if row.get("initial_optimum"):
            assert optimum == pytest.approx(float(row["initial_optimum"]), abs=2e-14)


def test_trajectory_peaks_and_shared_cases():
    summary = read("summary")
    data = group(read("trajectories"), "case")
    assert len(summary) == len(data) == 462
    peaks = {}
    for row in summary:
        history = data[(row["case"],)]
        times = [float(s["t"]) for s in history]
        assert times == [i * float(row["dt"]) for i in range(len(times))]
        assert times[-1] == float(row["horizon"])
        assert max(float(s["signed"]) for s in history) == float(row["peak"])
        assert float(history[-1]["signed"]) == float(row["terminal"])
        assert max(float(s["signed"]) for s in history if float(s["t"]) <= 1) == float(row["peak_one"])
        for s in history:
            assert abs(float(s["norm"]) - 1) < 1e-9
            assert float(s["signed"]) + 1e-12 >= float(s["magnitude"])
        key = tuple(row[k] for k in ("n", "alpha", "prep", "method", "left", "right", "dt"))
        peaks[key] = float(row["peak"])
    longer = group(read("long_time"), "n", "alpha", "prep", "method", "left", "right", "dt")
    assert len(longer) == 54
    for key, rows in longer.items():
        assert [float(r["t"]) for r in rows] == [i/4 for i in range(33)]
        if key in peaks:
            assert max(float(s["signed"]) for s in rows) == pytest.approx(peaks[key], abs=1e-12)


def test_first_width_search_is_complete():
    data = read("widths") + [dict(prep="pair", **row) for row in read("pair_widths")]
    groups = group(data, "n", "alpha", "prep", "method")
    assert len(groups) == 120
    for (n, _, prep, method), rows in groups.items():
        assert [int(r["width"]) for r in rows] == list(range(3, len(rows) + 3))
        assert int(rows[-1]["width"]) <= int(n)
        if prep != "pair" and method == "plane":
            assert rows[-1]["width"] == n
        assert rows[-1]["passed"] == "1"
        for r in rows:
            assert int(r["width"]) == 3 + int(r["left"]) + int(r["right"])
            success = float(r["peak_observed"] if prep == "pair" else r["peak"]) <= 0.01
            assert int(r["passed"]) == int(success)
            if success and prep == "pair":
                assert float(r["last_t"]) == 1.0


def test_mps_refinement_and_sampling():
    main, extra = read("mps"), read("mps_refinement")
    assert len(main) == 144 and len(extra) == 2
    for row in main + extra:
        assert float(row["fine_lower"]) <= float(row["fine_estimate"]) <= float(row["fine_upper"])
        assert row["fine_clipped"] == row["fine_zero_prefixes"] == "0"
        assert int(row["max_endpoint_bond"]) <= int(row["cap"])
        assert float(row["fine_dt"]) < float(row["coarse_dt"]) < float(row["dt"])
    groups = group(main, "n", "alpha", "prep", "method")
    assert len(groups) == 16
    for data in groups.values():
        assert [float(r["t"]) for r in data] == [i/8 for i in range(9)]
        assert {max(float(r[k + "_estimate"]) for r in data) <= 0.01
                for k in ("fine", "coarse")} in ({True}, {False})
