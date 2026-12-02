"""Offline force validation, distinct resolved references and common-root timings."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..coherent import make_fermion, make_s120
from ..exact_solver_comparison.frozen import _restore
from ..spcg_galerkin_scaling.projected_solver import Problem, explicit_system
from .forces import solve_force

BASE = Path(__file__).parent
OLD = BASE.parent / "exact_solver_comparison" / "results" / "snapshots"


def correlated(n):
    """A rank-two strictly positive MPO made by mixing two product roots."""
    rng = np.random.default_rng(73201)
    terms = []
    for j in range(2):
        a = tn.MPS(n, max_bond=1)
        a.tensors = []
        for i in range(n):
            u, _ = np.linalg.qr(rng.standard_normal((2, 2)))
            factor = (u * np.array([1.0, 0.26 + 0.31 * rng.random()])) @ u.T
            a.tensors.append(factor.reshape(1, 4, 1))
        terms.append(a)
    x = tn.add(*terms, beta=0.72)
    return tn.scale(x, 1 / tn.norm(x))


def data():
    out = {}
    for label in (
        "s120_II_midpoint_0.0673499",
        "s120_II_endpoint_0.0816151",
        "fermion_I_seed_0.0010000",
    ):
        with np.load(OLD / (label + ".npz"), allow_pickle=False) as f:
            x = _restore(f, "x")
            out[label] = x, matrix_to_mpo(f["rhs"], x.n)
    x = correlated(5)
    a = matrix(x)
    for model, make in (("pump", make_fermion), ("s120", make_s120)):
        out[model + "_correlated5"] = x, matrix_to_mpo(make(x.n).rhs(a @ a), x.n)
    return out


def resolved(x, source, cutoff=1e-12):
    a, r = matrix(x), matrix(source)
    p = Problem(x, source, "none", cutoff)
    b, k = explicit_system(p)
    weights, u = np.linalg.eigh(a)
    sums = weights[:, None] + weights
    rhs = u.conj().T @ r @ u
    keep = abs(sums) > cutoff * np.max(abs(sums))
    ambient = u @ np.divide(rhs, sums, out=np.zeros_like(rhs), where=keep) @ u.conj().T
    projected = (b @ (b.conj().T @ ambient.ravel()).real).reshape(a.shape)
    g, V = np.linalg.eigh(k)
    valid = abs(g) > cutoff * np.max(abs(g))
    br = V.T @ (b.conj().T @ r.ravel()).real
    coords = V @ np.divide(br, g, out=np.zeros_like(br), where=valid)
    galerkin = (b @ coords).reshape(a.shape)
    radial = lambda f: f - a * np.vdot(a, f).real
    f, h = radial(projected), radial(galerkin)
    meta = dict(
        n=x.n,
        state_bond=x.bond_dimension(),
        dim=p.space.dimension,
        full=b.shape[0],
        eigmin=float(weights[0]),
        min_resolved_ambient=float(np.min(abs(sums[keep]))),
        min_resolved_projected=float(np.min(abs(g[valid]))),
        ambient_null_source=float(np.linalg.norm(rhs[~keep])),
        projected_null_source=float(np.linalg.norm(br[~valid])),
        ambient_nullity=int((~keep).sum()),
        projected_nullity=int((~valid).sum()),
        relative_order_gap=float(np.linalg.norm(f - h) / np.linalg.norm(f)),
        ambient_exact_full_after=float(np.linalg.norm(a @ f + f @ a - r)),
        projected_exact_full_after=float(np.linalg.norm(a @ h + h @ a - r)),
        ambient_exact_projected_after=float(
            np.linalg.norm((b.conj().T @ (a @ f + f @ a - r).ravel()).real)
        ),
        projected_exact_projected_after=float(
            np.linalg.norm((b.conj().T @ (a @ h + h @ a - r).ravel()).real)
        ),
        exact_ambient_radial=float(np.vdot(a, projected).real),
        exact_projected_radial=float(np.vdot(a, galerkin).real),
        exact_projected_before_radial=float(
            np.linalg.norm(
                (b.conj().T @ (a @ galerkin + galerkin @ a - r).ravel()).real
            )
        ),
    )
    return {"S-PCG": f, "S-II-P": h}, meta


def baseline(x, r, ref):
    p = Problem(x, r, "none", 1e-12)
    op = LinearOperator((len(p.b),) * 2, matvec=p.apply, rmatvec=p.apply, dtype=float)
    v, stop, it, *_ = lsmr(op, p.b, atol=0.0, btol=0.0, conlim=0, maxiter=100)
    f = matrix(p.space.decode(v))
    a = matrix(x)
    f -= a * np.vdot(a, f).real
    return dict(
        iterations=int(it),
        status=int(stop),
        relative_projected_residual=float(
            np.linalg.norm(p.apply(v) - p.b) / np.linalg.norm(p.b)
        ),
        relative_forward_error=float(np.linalg.norm(f - ref) / np.linalg.norm(ref)),
    )


def run():
    cases = data()
    allrows = []
    detail = {}
    for case, (x, r) in cases.items():
        exact, meta = resolved(x, r)
        detail[case] = meta
        if "midpoint" in case:
            meta["unpreconditioned_lsmr_100"] = baseline(x, r, exact["S-II-P"])
        if "correlated" in case:
            settings = [
                (metric, k, 16, "native")
                for metric in ("identity", "product", "pair", "charge-spectrum")
                for k in (2, 8, 24, 100)
            ]
            settings.extend([("product", 80, w, "auto") for w in (4, 16)])
        elif "midpoint" in case:
            settings = [
                (metric, k, 16, "native")
                for metric in (
                    "identity",
                    "product",
                    "jacobi",
                    "pair",
                    "charge-spectrum",
                )
                for k in (2, 8, 24, 100)
            ]
            settings += [("local-spectrum", k, 16, "split") for k in (2, 8, 24, 100)]
            settings += [
                ("product", 100, 16, chart)
                for chart in ("native", "auto", "split")
                for repeat in range(3)
            ]
        else:
            settings = [("identity", k, 16, "auto") for k in (4, 16, 100)]
        for arm in ("S-PCG", "S-II-P"):
            for metric, k, work, chart in settings:
                if arm == "S-PCG" and metric == "jacobi":
                    continue
                use_pos = bool(meta["eigmin"] > 1e-13)
                f, z = solve_force(
                    x,
                    r,
                    arm,
                    metric=metric,
                    maxiter=k,
                    rtol=1e-11,
                    work=work,
                    force_cap=32,
                    positive=use_pos,
                    chart=chart,
                    restart=64,
                )
                a = matrix(x)
                v = matrix(f)
                raw = matrix(r)
                actual = np.linalg.norm(a @ v + v @ a - raw)
                if abs(actual - z["full_residual"]) > 2e-9 * max(1.0, actual):
                    raise ArithmeticError("original physical defect mismatch")
                forward = np.linalg.norm(v - exact[arm]) / np.linalg.norm(exact[arm])
                allrows.append(
                    dict(
                        case=case,
                        arm=arm,
                        requested_iterations=k,
                        work_cap=work,
                        repeat_index=sum(
                            q["case"] == case
                            and q["arm"] == arm
                            and q["requested_iterations"] == k
                            and q["work_cap"] == work
                            and q["requested_metric"] == metric
                            and q["chart_request"] == chart
                            for q in allrows
                        ),
                        chart_request=chart,
                        relative_forward_error=float(forward),
                        **z,
                    )
                )
    output = BASE / "results"
    output.mkdir(exist_ok=True)
    (output / "frozen_resolved.json").write_text(
        json.dumps(detail, indent=2, allow_nan=False) + "\n"
    )
    with (output / "frozen_forces.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(allrows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
    print(len(allrows), "native solves on", len(cases), "common roots")


if __name__ == "__main__":
    run()
