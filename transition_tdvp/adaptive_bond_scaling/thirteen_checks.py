"""Independent checks for the 13-site interacting reference. Run after generating roots."""

import csv

import numpy as np
from scipy import sparse

from ..noncommuting_drive.observer import WIDTHS, Observer
from ..noncommuting_drive.protocol import gate
from ..rank_controlled_siip.reference import basis
from ..study_b_prepared_siip.large import core
from .design import DATA, T, design, read, ref, roots, save
from .thirteen import LOSS_RADIUS, ROOT_RADIUS, observe, physical
from .windows import RADIUS, optimum


def small(case):
    """Repeat the complete nine-spin path using direct physical preparation and gates."""
    n, v, p, events = design(case, 5)
    assert n == 9
    dense = Observer(n, v, T)
    y = dense.root.copy()
    errors = {}

    def compare(key, value, bound):
        err = float(abs(value))
        assert err < bound, (key, err, bound)
        errors[key] = max(errors.get(key, 0.0), err)

    def check(k, a, x, info):
        nonlocal y
        if k:
            e = events[k - 1]
            j = e["j"]
            if e["op"] == "bath":
                z = dense.bath(j, p)
            else:
                g = gate(v)
                u = sparse.kron(
                    sparse.kron(sparse.eye(2**j), g), sparse.eye(2 ** (n - j - 3)), format="csr"
                )
                u = u[dense.even][:, dense.even]
                y = u @ y @ u.getH()
                z = dense.kick(j, g)
            for w in WIDTHS:
                compare(e["op"], z[f"L{w}"] - info[f"L{w}"], LOSS_RADIUS)
            compare("omitted", info["omitted"] - np.linalg.norm(dense.root - y), ROOT_RADIUS)
            compare("entropy", info["entropy"] - z["entropy"], LOSS_RADIUS)
        compare("density", np.linalg.norm(physical(a, n // 2) - dense.rho), 1e-11)
        compare("root", np.linalg.norm(physical(x, n // 2) - dense.root), ROOT_RADIUS)

    observe(case, 5, False, check)
    return {"case": case, "max_abs": errors, "events": len(events)}


def convergence():
    """Change propagator and independently recompute the preparation."""
    alt, checks = core.taylor(6, 0.5, T, budget=1e-16)
    delta = np.linalg.norm(alt - basis.density(6, T, 0.5))
    assert delta < 1e-13
    return dict(**checks, density_gap=float(delta))


def estimate(converged):
    """Numerical check on root sensitivity, separate from the empirical radius."""
    info = {}
    for case in ("13dhalf", "13dweak"):
        archive = read(ref(case))
        rows = [archive["initial"], *archive["rows"]]
        ev = min(r["min_eigenvalue"] for r in rows if "min_eigenvalue" in r)
        residual = max(r.get("root_residual", 0.0) for r in rows)
        cast = max(r["cast_error"] for r in rows)
        # Random-unitary operations contract Frobenius differences and never
        # decrease the minimum eigenvalue. Ignore subsequent floating roundoff
        # in this sensitivity diagnostic, as documented.
        dr = converged["density_gap"] + converged["density_rad"]
        assert ev > max(dr, residual)
        spectral = (dr + residual) / (np.sqrt(ev - dr) + np.sqrt(ev - residual))
        assert spectral + cast < ROOT_RADIUS
        info[case] = {
            "events": len(rows) - 1,
            "minimum_eigenvalue": ev,
            "maximum_residual": residual,
            "sensitivity": float(spectral),
            "maximum_cast": cast,
        }
    return info


def smallest():
    """Check all three-site windows. Give explicit width bounds on unresolved maps."""
    for case in ("13dweak", "13dhalf"):
        run = read(ref(case))
        loc = roots(case)
        assert len(run["rows"]) == 34

        def load(i, loc=loc):
            x = np.asarray(np.load(loc / f"{i}.npy", mmap_mode="r"), dtype=complex)
            norm = np.linalg.norm(x)
            assert abs(norm - 1) < 5e-8
            x /= norm
            return x

        x = load(0)
        for r in run["rows"]:
            if r.get("unchanged"):
                d, delta, gap = 0.0, 0.0, 0.0
            else:
                y = load(r["event"])
                if r["op"] == "kick":
                    x = y
                    continue
                delta = np.linalg.norm(x - y)
                d, _, gap = optimum(x, y, 13, r["j"], 3, hermitian=True)
                assert d <= delta + RADIUS
                x = y
            meta = {key: r[key] for key in ("event", "k", "layer", "j")}
            for goal, tol in [
                ("1pct", 0.01),
                ("0.3pct", 0.003),
                ("0.1pct", 0.001),
                ("D5", 0.01 / 30),
            ]:
                lower = 4 if d - RADIUS >= tol else 3
                upper = 3 if d + RADIUS < tol else 13
                yield dict(
                    case=case,
                    **meta,
                    goal=goal,
                    tol=tol,
                    edge=int(r["j"] in (0, 10)),
                    width_tested=3,
                    left=r["j"],
                    floor=d,
                    identity=delta,
                    radius=RADIUS,
                    w_min=lower,
                    w_max=upper,
                    sq_identity_gap=gap,
                )


def support():
    rows = list(smallest())
    with (DATA / "thirteen_w3.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    overlap = [small(c) for c in ("9dhalf", "9dweak")]
    smaller_step = convergence()
    results = {
        "overlap": overlap,
        "preparation": smaller_step,
        "sensitivity": estimate(smaller_step),
    }
    save(DATA / "thirteen_checks.json", results)
    print(results, flush=True)
    support()


if __name__ == "__main__":
    main()
