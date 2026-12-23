"""Compatibility audit for the adaptive study. Never open archived data."""

import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "b0d71d2048ab69ac10ef679a0f288f54547a2491"


def inventory(root):
    # Reuse the reviewed independent list of required paths and checkpoint
    # clocks, overriding its previous study revision and output directory.
    file = HERE.parents[1] / "dynamical_markov" / "legacy" / "audit.py"
    spec = importlib.util.spec_from_file_location("checked_paths", file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.BASE = BASE
    before, paths = mod.check_folder(root / "baseline")
    after, other = mod.check_folder(root / "candidate")
    for key in (
        "base",
        "threads",
        "seed",
        "controller",
        "system",
        "machine",
        "python",
        "numpy",
        "scipy",
    ):
        assert before[key] == after[key], key
    old, new = before["sources"], after["sources"].copy()
    # The driver script itself is inside the candidate worktree only.
    driver = "transition_tdvp/adaptive_spatial_siip/legacy/replay.py"
    if driver in new:
        assert new.pop(driver) == hashlib.sha256((HERE / "replay.py").read_bytes()).hexdigest()
    assert old == new, "replayed legacy modules changed"
    assert paths.keys() == other.keys() and len(paths) == 41
    for name, digest in new.items():
        assert hashlib.sha256((HERE.parents[2] / name).read_bytes()).hexdigest() == digest, name
    return mod, paths, other


def verify(root=HERE):
    mod, paths, other = inventory(root)

    def numerical(row):
        return {k: v for k, v in row.items() if k not in mod.CLOCKS}

    rows = []
    for (family, case), (run, points, errors) in paths.items():
        replay, fresh, updates = other[family, case]
        assert numerical(run) == numerical(replay), case
        assert list(map(numerical, points)) == list(map(numerical, fresh)), case
        margin = 0.0 if family == "spatial" else 2.0e-6
        passed = max(updates) + margin < 0.01
        assert passed == (family != "historical")
        rows.append(
            dict(
                suite=family,
                case="/".join(map(str, case)),
                backend=mod.backend(family, case),
                endpoints=len(points),
                peak_base=max(errors),
                peak_candidate=max(updates),
                margin=margin,
                peak_t=points[errors.index(max(errors))]["t"],
                final=updates[-1],
                max_difference=max(abs(x - y) for x, y in zip(errors, updates)),
                base_seconds=run["seconds"],
                candidate_seconds=replay["seconds"],
                status="pass" if passed else "historical failure",
            )
        )
    for group in mod.SUITES:
        g = [r for r in rows if r["suite"] == group]
        print(
            group,
            len(g),
            "paths",
            sum(r["endpoints"] for r in g),
            "endpoints",
            max(r["peak_candidate"] for r in g),
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out
    rows = verify(out)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
