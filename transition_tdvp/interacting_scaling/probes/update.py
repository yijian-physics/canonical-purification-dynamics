"""One isolated or prepared channel. No physical state or test labels enter the fit."""

from contextlib import nullcontext
from time import perf_counter, process_time
from unittest.mock import patch
import numpy as np
from ...causal_sweep_lift import make_lift
from ...compact_siip import ranked
from ...compact_siip.adaptive import tt
from ...pump_scaling.kernels import round_root
from ...dynamical_markov import lift
from ...adaptive_spatial_siip.crossing import rss


def size(y):
    return dict(rank=max(a.shape[-1] for a in y), bytes=sum(a.nbytes for a in y))


def metrics(info):
    keys = "status backend forces solves steps retries rank_retries iterations matvecs work_rank max_rank max_dim max_res compression setup_s solve_s source_s action_s post_res post_abs scratch_bytes strict_retries".split()
    row = {k: info[k] for k in keys if k in info}
    row["velocity_bond"] = max([d.get("work", 0) for d in info.get("details", [])] + [0])
    row["methods"] = sorted(set(d["method"] for d in info.get("details", []) if "method" in d))
    return row


def apply(y, j, d, u, arm, seconds):
    tic = perf_counter()
    cpu = process_time()
    a = [x.copy() for x in y]
    op = np.array([[0.0, 1.0], [1.0, 0.0]])
    gate = None
    if arm == "lift":
        engine = make_lift(len(a), y=a)
        l, w, gate, cut = engine.step(lift.Op("mix", j, d, -0.5 * np.expm1(-2 * u)))
        q = engine.history[-1]
        bill = engine.bill()
        row = dict(
            status="complete",
            backend="polar",
            left=l,
            w=w,
            r=bill["max_fit"],
            defect=q["defect"],
            displacement=q["displacement"],
            work_rank=bill["work_bond"],
            workspace=bill["estimated_peak"],
            queries=[[x["off"], x["r"]] for x in q["queries"]],
        )
        path = [(0.0, a), (u, engine.y.tensors)]
    else:
        disabled = arm == "disabled"
        context = patch.object(ranked.old, "orbit", lambda *a: None) if disabled else nullcontext()
        shift = 0.0
        if arm == "round":
            # The discarded root-norm allowance is shared over the full chain.
            z = tt(a)
            z.move_center(0)
            z.move_center(len(a) - 1)
            slim, shift = round_root(z, z.bond_dimension(), relative_tol=0.00045)
            a = slim.tensors
        with context:
            path, info = ranked.expose(
                a,
                {j: op, j + d - 1: op},
                u,
                policy=ranked.Policy(
                    newton=4, rtol=0.00025, tol=0.0003, newton_tol=0.0003, inexact=0.000005
                )
                if arm == "relaxed"
                else ranked.Policy(),
                seconds=max(0.0, seconds - (perf_counter() - tic)),
            )
        row = metrics(info)
        row.update(input_shift=shift, initial_rank=size(a)["rank"])
        if disabled:
            assert row["backend"] != "orbit"
    row.update(
        seconds=perf_counter() - tic,
        cpu=process_time() - cpu,
        rss=rss(),
        arm=arm,
        **size(path[-1][1]),
    )
    return path, row, gate
