"""Replay a published Galerkin continuation and save its opening and terminal spatial roots."""

import argparse
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import tdvp
from .bridge import opening, step_lower


def archive(journal):
    journal = Path(journal)
    with gzip.open(journal, "rt") as stream:
        run = json.load(stream)
    if run["rows"][-1]["kind"] != "completed":
        raise ValueError("An endpoint archive requires a completed trajectory")
    case = tdvp.Run(**run["case"])
    blocks = "_block" in journal.name
    replicas = 2 if "_nodes2" in journal.name else 1
    expected = [row for row in run["rows"] if row["kind"] in ("opening", "accepted")]
    snapshots = {}
    replay = []

    def capture(time, root):
        if time == case.start or time == case.stop:
            prefix = "opening" if time == case.start else "terminal"
            snapshots.update(
                {f"{prefix}_{i}": core.copy() for i, core in enumerate(root.tensors)}
            )

    tdvp.drive(
        case,
        replay.append,
        capture,
        opening_fn=partial(opening, blocks=blocks, replicas=replicas),
        step_sign=partial(step_lower, blocks=blocks),
    )
    observed = [row for row in replay if row["kind"] in ("opening", "accepted")]
    if replay[-1]["kind"] != "completed" or len(snapshots) != 2 * case.n:
        raise RuntimeError("Replay did not return both requested spatial roots")
    np.testing.assert_array_equal(
        [r["t"] for r in observed], [r["t"] for r in expected]
    )
    np.testing.assert_allclose(
        [r["cp_bound"] for r in observed],
        [r["cp_bound"] for r in expected],
        rtol=1e-6,
        atol=2e-11,
    )
    path = journal.with_suffix("").with_suffix(".npz")
    np.savez_compressed(
        path,
        n=case.n,
        times=[case.start, case.stop],
        basis="X",
        paired_indices="2*row+column",
        **snapshots,
    )
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "journal": journal.name,
        "journal_sha256": hashlib.sha256(journal.read_bytes()).hexdigest(),
        "replayed_checkpoints": len(observed),
        "max_checkpoint_bound": max(r["cp_bound"] for r in observed),
        "terminal_bound": observed[-1]["cp_bound"],
    }


def load(path, checkpoint="terminal"):
    if checkpoint not in ("opening", "terminal"):
        raise ValueError("Choose opening or terminal")
    with np.load(path, allow_pickle=False) as stored:
        n = int(stored["n"])
        return [stored[f"{checkpoint}_{i}"] for i in range(n)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    print(json.dumps(archive(args.journal), indent=2))
