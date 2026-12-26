"""Run the weighted solver from a clean seed. Creates a new result directory."""

import os
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["AXIS"] = "Z"
import argparse, json, csv
from contextlib import redirect_stdout


def schedule(p, cap):
    n1 = "222211" if cap <= 32 else "22221111"
    ps = [(0.48, n1), (0.45, "222211"), (0.43, "2"), (0.415, "2"), (0.40, "22221111")]
    out = []
    for q, s in ps:
        if q > p:
            out.append((round(q * 100, 8), s))
        elif q == p:
            out.append((round(q * 100, 8), s if len(s) > 1 else "22221111"))
            return out
    out.append((round(p * 100, 8), "22221111"))
    return out


def main():
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--n", type=int, default=32, choices=[32, 64, 128, 256])
    opt.add_argument(
        "--p", type=float, default=0.40, help="Z error probability, tested from .40 to .48"
    )
    opt.add_argument("--cap", type=int, default=32)
    opt.add_argument(
        "--input-cap", type=int, help="Override the clean ground-state bond dimension"
    )
    opt.add_argument(
        "--w", type=float, default=2.1, help="Product tilt. Use 1.0 for the control."
    )
    opt.add_argument("--seed", choices=["e", "b"], default="e")
    opt.add_argument("--out", type=Path, required=True)
    opt.add_argument(
        "--extra", type=int, default=0, help="Number of extra one-site passes at final p"
    )
    opt.add_argument(
        "--rows", type=int, default=0, help="Optional count of raw-row Born samples (0 or >=2)"
    )
    opt.add_argument(
        "--lowmem", action="store_true", help="Recompute blocks of right environments on demand"
    )
    opt.add_argument(
        "--checkpoint",
        action="store_true",
        help="Atomically save sweep_state.npz after each pass",
    )
    opt.add_argument(
        "--resume-from",
        type=Path,
        help="Use sweep_state.npz from a run with identical parameters",
    )
    args = opt.parse_args()
    if args.resume_from:
        args.resume_from = args.resume_from.resolve(strict=True)
    if args.rows == 1 or args.rows < 0:
        opt.error("Use zero or at least two row samples")
    if args.lowmem:
        os.environ["LOWMEM"] = "1"
    if (
        (args.input_cap is not None and args.input_cap < 4)
        or not (0.4 <= args.p < 0.5)
        or args.w <= 0
        or args.cap < 4
        or args.extra < 0
    ):
        opt.error("Set 0.40 <= p < 0.50, w>0, cap>=4 and extra>=0 for this endpoint driver.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["ROOTS"] = str(out)
    os.chdir(out)
    from series import series, Dgs, inputs
    from observe import linear, environments
    from measure import extras, scan
    import numpy as np

    n, cap, p = args.n, args.cap, args.p
    if args.input_cap is not None:
        Dgs[n] = args.input_cap
    stages = schedule(p, cap)
    pc, last = stages[-1]
    stages[-1] = (pc, last + "1" * args.extra)
    key = "trial" + str(pc) + "n" + str(n) + "b" + str(cap)
    print("Running", key, "in", out, flush=True)
    with open(out / "sweeps.log", "w") as f, redirect_stdout(f):
        delta = series(
            n,
            cap,
            args.w,
            args.seed,
            stages,
            name="trial",
            checkpoint=out / "sweep_state.npz" if args.checkpoint else None,
            resume=args.resume_from,
        )
    checks = extras(key, p)
    vals = [
        dict(**a, **checks)
        for a in scan(key, p, cap, args.seed)
        if a["frac"] in [1 / 8, 1 / 16, 1 / 4]
    ]
    with open(out / "measurements.csv", "w") as f:
        dst = csv.DictWriter(f, fieldnames=list(vals[0]))
        dst.writeheader()
        dst.writerows(vals)
    central = [x for x in vals if x["kind"] == "center"]
    test = next(q for q in central if q["frac"] == 0.125)
    with (Path(__file__).resolve().parent / "bounds.csv").open() as f:
        bounds = {
            (int(r["n"]), int(r["r"]), float(r["p"])): float(r["lower"])
            for r in csv.DictReader(f)
        }
    warnings = []
    lo = 0.0
    for x in central:
        L = bounds.get((n, x["r"], p), x["C0"])
        if x["frac"] == 0.125:
            lo = L
        if not (L - 1e-9 <= x["T"] <= 1 + 1e-9):
            warnings.append("Bound violation at r=" + str(x["r"]))
    maxxx = max(abs(x["XXratio"] - 1) for x in vals)
    maxd = max(abs(x["DcenterRatio"] - 1) for x in central)
    if maxxx > 0.02 or maxd > 0.02 or checks["nnbulk"] > 0.02:
        warnings.append("Physical check exceeds 2%")
    if delta > 0.005:
        warnings.append("Last sweep displacement exceeds 0.005")
    if checks["window4max"] > 0.002:
        warnings.append("Four-site trace distance exceeds 0.002")
    psi = inputs(n, Dgs[n])
    i = (n - test["r"]) // 2
    cin = linear(psi, environments(psi), [(i, i + test["r"])])[2][0]
    input_bias = cin / test["C0"] - 1
    if abs(input_bias) > 0.1 * abs(1 - test["T"]):
        warnings.append("Clean input error exceeds one tenth of the observed deficit")
    diag = dict(
        n=n,
        p=p,
        cap=cap,
        input_cap=Dgs[n],
        w=args.w,
        seed=args.seed,
        stages=stages,
        checkpoint=key + ".npz",
        center_T=test["T"],
        center_C0=test["C0"],
        center_G=test["G"],
        input_C_relative_bias=input_bias,
        center_G_over_input_C=test["G"] / cin,
        center_lower=lo,
        center_physical_ratio=test["XXratio"],
        last_displacement=delta,
        max_XX_relative_error=maxxx,
        max_string_relative_error=maxd,
        **checks,
        diagnostic_warnings=warnings,
        certified=False
    )
    if args.rows:
        from rows import test as sample_rows

        diag["unprojected_row_test"] = sample_rows(key, p, args.rows)
    (out / "checks.json").write_text(json.dumps(diag, indent=2) + "\n")
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
