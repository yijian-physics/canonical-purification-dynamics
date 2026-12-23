"""Physical replays. Each row runs in its own interpreter at checkout root."""

import argparse
from pathlib import Path
from unittest.mock import patch
import subprocess
import sys
import os

PIN = "e2f5fbf0910aa9a1191bd1e251618ceca925cf43"
ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve()
HOLD = 481563
OTHER = "primary_5_0 refined_5_0 primary_5_0.5 refined_5_0.5 primary_7_0 refined_7_0 primary_7_0.5 refined_7_0.5 primary_9_0 long_5_0.5 long_7_0 large_17_0 large_33_0 large_65_0 rotated_7241 rotated_197863 halfmix pair".split()
STRESS = ["stress_17_0.5", "stress_33_0.5", "stress_65_0.5"]
GROUPS = {
    "other": OTHER,
    "stress": STRESS,
    "nine": ["primary_9_0.5"],
    "hold": [f"rotated_{HOLD}"],
    "transfer": [f"direct_{i:02d}" for i in range(6)] + [f"scale_{i:02d}" for i in range(22)],
}


def run(args):
    checkout = Path.cwd()
    if args.arm == "base":
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == PIN
        assert not subprocess.check_output(["git", "status", "--porcelain"])
    sys.path.insert(0, str(checkout))
    sys.path.insert(1, str(checkout / "transition_tdvp/scaling_adaptive_siip"))
    import cross, cross_forces, transfer
    from transition_tdvp import compact_siip
    from transition_tdvp.adaptive_spatial_siip import transfer_runs as tr

    if args.arm == "base":
        from transition_tdvp.compact_siip import scaling as solver
    else:
        from transition_tdvp.compact_siip import ranked as solver
    assert Path(solver.__file__).resolve().is_relative_to(checkout)
    out = args.root / args.arm
    cache = args.root / ("cache-" + args.arm)
    if args.double:
        out = out / "twice"
    name = args.name
    cases = cross.cases

    def extra():
        yield from cases()
        yield f"rotated_{HOLD}", dict(seed=HOLD, seconds=180.0)

    with patch.object(compact_siip, "scaling", solver), patch.object(cross, "cases", extra):
        if name.startswith(("direct_", "scale_")):
            group, index = name.split("_")
            budget = tr.budget
            a = argparse.Namespace(
                checkout=checkout, group=group, index=int(index), method="candidate", out=out
            )
            with patch.object(tr, "budget", lambda c: (2 if args.double else 1) * budget(c)):
                transfer.run_one(a)
        else:
            if args.double:
                assert name == "primary_9_0.5"
            cross_forces.run("candidate", name, out, cache, args.double)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["base", "new"])
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--double", action="store_true")
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.name in GROUPS:
        for name in GROUPS[args.name]:
            subprocess.run(
                [sys.executable, "-Bu", str(DRIVER), args.arm, str(args.root), name, *sys.argv[4:]],
                check=True,
            )
    else:
        run(args)
