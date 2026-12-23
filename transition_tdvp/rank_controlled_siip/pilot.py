"""Exploratory measurements only. Run before freezing the final policy."""

import argparse
from pathlib import Path
from ..compact_siip import ranked
from ..adaptive_spatial_siip import transfer_runs as tr
from ..scaling_adaptive_siip import transfer
from ..adaptive_spatial_siip.crossing import save


def run(i, tol, out):
    case = tr.grid()[i]
    r = transfer.measured(tr, ranked, case, ranked.Policy(loose=tol, local_tol=tol))
    s = r["info"]
    print(
        i, tol, s["status"], s["total_s"], s["max_rank"], s["reached"], s["peak_upper"], flush=True
    )
    save(out, r["rows"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("tol", type=float)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.index, args.tol, args.out)
