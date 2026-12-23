"""Offline development-only diagnostics of the unitary fit and same-site handoff."""

import csv
from unittest.mock import patch

import numpy as np

from ..interacting_scaling import policy
from ..multilayer_scaling import compact, config, worker
from . import lift
from .design import OUT


def fit_distance(X, T):
    # min_U ||U X - T||_F. Only the span of X,T is needed.
    _, tri = np.linalg.qr(np.column_stack([X, T]))
    A, B = np.hsplit(tri, 2)
    u, _, v = np.linalg.svd(B @ A.T, full_matrices=False)
    return float(np.linalg.norm((u @ v) @ A - B))


def run(key, mode):
    job = config.JOBS[key]
    n = job["n"]
    y = worker.load(config.HERE / "inputs" / (job["source"] + ".npz"))
    M = (n // 2) * 5
    obs = compact.Observer(n, job["v"], job["t"])
    K = worker.kraus(job["q"])
    frozen = mode == "published"
    if frozen:
        ctrl = worker.convert(y, config.read(worker.POLICY)["new"])
    else:
        ctrl = lift.make(y, M, feedback=mode == "feedback")
    previous = {}
    for e in list(config.events(job))[:M]:
        j = e["j"]
        x = policy.old.block(lift.clone(ctrl.a), j, 3)
        expected = lift.apply(K, lift.marginal(x, 3, 0, 3))
        fits = []
        polar = policy.polar

        def trace(X, T, reg, fits=fits, polar=polar):
            g = polar(X, T, reg)
            fits.append(
                (
                    fit_distance(X, T),
                    float(np.linalg.norm(g.act(X[None])[0] - T)),
                    float(np.linalg.norm(T - X)),
                )
            )
            return g

        with patch.object(policy if frozen else lift, "polar", trace):
            *_, mass = ctrl.channel(j, 3, K)
        meta = ctrl.history[-1]
        t = meta.get("trials", [])
        selected = max([0] + [i for i, v in enumerate(t) if v.get("accepted")])
        opt, fit, pred = fits[0 if frozen else selected + 1]
        assert fit + 1.0e-10 >= opt
        z = policy.old.block(lift.clone(ctrl.a), j, 3)
        discrepancy = expected - lift.marginal(z, 3, 0, 3)
        if not frozen:
            assert abs(fit - meta["fit_defect"]) < 1.0e-12
            assert abs(lift.norm(discrepancy) - meta["post_marginal"]) < 1.0e-10
        obs.step(j, job["q"])
        error, radius = obs.score(ctrl.y.tensors)
        fb = meta["feedback"]
        prev = previous.get(j)
        previous[j] = discrepancy
        yield dict(
            key=key,
            mode=mode,
            k=e["k"],
            j=j,
            left=meta["left"],
            width=meta["width"],
            rank=meta["rank"],
            retained=meta["retained"],
            omitted=meta["omitted"],
            prediction=pred,
            optimal_gap=opt,
            fit_gap=fit,
            pretrial=meta.get("trigger"),
            pred_marginal=meta.get("pred_marginal"),
            fit_marginal=meta.get("fit_marginal"),
            post_marginal=lift.norm(discrepancy),
            mass=mass,
            split=meta["displacement"],
            unitary=meta["defect"],
            message_bytes=meta.get("moment_bytes", 0),
            feedback_age=fb["age"],
            feedback_accept=fb["accepted"],
            feedback_reason=fb.get("reason"),
            feedback_cos=fb.get("cosine"),
            feedback_size=fb.get("shift"),
            same_site_cos=lift.cosine(discrepancy, prev) if prev is not None else None,
            selected_trial=t[selected]["kind"] if t else "legacy",
            raw=error,
            radius=radius,
        )


def main():
    worker.initialize()
    dest = OUT / "development/lift_fit.csv"
    dest.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    for key in ("s11c-5", "r11c", "r9d"):
        for mode in ("published", "candidate", "feedback"):
            new = list(run(key, mode))
            print(key, mode, max(r["raw"] for r in new), flush=True)
            rows.extend(new)
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()
