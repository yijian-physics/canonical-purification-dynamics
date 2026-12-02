"""Residual-based work refinement for isolated native force requests."""

from time import perf_counter
from .forces import solve_force


def solve_adaptive(x, rhs, arm, *, minimum, maximum, force_cap=None, **options):
    """Grow the ambient Krylov cap or the returned force cap independently of χ_X.

    The root, support and projected coordinate equation are identical on retry.
    A returned physical velocity may be used only under the caller's policy.
    No retry or success flag changes the acceptance ledger of the trajectory.
    """
    if not 1 <= minimum <= maximum:
        raise ValueError("invalid adaptive work caps")
    start = perf_counter()
    prior = options.pop("prior", None)
    cap = minimum
    best = None
    trials = []
    while True:
        f, report = solve_force(
            x,
            rhs,
            arm,
            work=cap,
            force_cap=(cap if force_cap is None else min(cap, force_cap)),
            prior=prior,
            **options,
        )
        error = (
            report["ambient_residual"]
            if arm == "S-PCG"
            else report["projected_residual"]
        )
        trials.append(
            dict(
                cap=cap,
                seconds=report["seconds"],
                matvecs=report["matvecs"],
                original_residual=error,
                projected_residual=report["projected_residual"],
                full_physical=report["full_residual"],
                tolerance=report["original_tolerance"],
            )
        )
        if best is None or error < best[0]:
            best = error, f, report
        if report["status"] == "resolved" or cap == maximum:
            break
        # Both conditional inverses may be ill-conditioned. Restart from the
        # same physical initialization; the previous arm A return has already
        # been projected and is not its unprojected Krylov solution.
        cap = min(maximum, 2 * cap)
    _, f, report = best
    return f, dict(
        report,
        adaptive_trials=trials,
        all_matvecs=sum(t["matvecs"] for t in trials),
        all_seconds=perf_counter() - start,
        retry_count=len(trials) - 1,
    )


def main():
    import csv
    from .frozen_forces import data, BASE

    cases = data()
    rows = []
    for key in ("s120_correlated5", "pump_correlated5"):
        x, r = cases[key]
        for arm in ("S-PCG", "S-II-P"):
            f, z = solve_adaptive(
                x,
                r,
                arm,
                minimum=2,
                maximum=16,
                maxiter=60,
                rtol=1e-4,
                positive=True,
                chart="split",
                metric="product",
            )
            best = min(
                z["adaptive_trials"], key=lambda trial: trial["original_residual"]
            )
            for trial in z["adaptive_trials"]:
                rows.append(
                    dict(
                        case=key,
                        arm=arm,
                        target_met=z["status"] == "resolved",
                        total_seconds=z["all_seconds"],
                        returned_cap=best["cap"],
                        **trial,
                    )
                )
    with (BASE / "results" / "frozen_work.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
