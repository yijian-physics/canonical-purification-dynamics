"""Evolve a wide asymmetric moving-cut lift and score held signed-root snapshots."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from .tensor import ConditionalRing
from .study import clocks, OUT, MARKS


def _checkpoint(state, path):
    rng = state._stream_rng
    meta = dict(
        center=state.center, rng=None if rng is None else rng.bit_generator.state
    )
    np.savez(
        path,
        *state.tensors,
        order=state.order,
        meta=json.dumps(meta),
        **{f"q{j}": v for j, v in enumerate(state.q)},
    )


def _resume(state, path):
    with np.load(path) as z:
        order = tuple(map(int, z["order"]))
        if sorted(order) != list(range(state.n)):
            raise ValueError("checkpoint site labels do not match the configured ring")
        if state.layout in ("moving", "stream", "contracted"):
            if order != tuple((j + order[0]) % state.n for j in range(state.n)):
                raise ValueError(
                    "a moving-cut continuation requires natural cyclic site order"
                )
        elif order != state.order:
            raise ValueError(
                "checkpoint storage layout does not match the configured ring"
            )
        state.order = order
        state.tensors = [z[f"arr_{j}"] for j in range(state.n)]
        state.q = [z[f"q{j}"] for j in range(state.n + 1)]
        meta = json.loads(z["meta"].item())
        state.center = meta["center"]
        if meta["rng"] is not None:
            state._stream_rng = np.random.default_rng()
            state._stream_rng.bit_generator.state = meta["rng"]


def run(
    n,
    alpha,
    prep,
    cap,
    left,
    right,
    dt,
    horizon,
    layout,
    seam_factor,
    snapshots,
    switch=None,
    late_left=None,
    late_right=None,
    late_cap=None,
    verify_prefix=None,
    resume_root=None,
    resume_from=None,
    seam_policy="fixed",
):

    state = ConditionalRing(n, cap, prep, layout, seam_factor, seam_policy=seam_policy)
    snapshots.mkdir(parents=True, exist_ok=True)
    times = list(clocks(horizon, dt))
    continuation = resume_root is not None or resume_from is not None
    checkpoint_hash = None
    if continuation:
        import hashlib

        if (
            switch is not None
            or resume_from not in times
            or resume_root is None
            or resume_from >= horizon
        ):
            raise ValueError(
                "continuation needs a saved start clock before its horizon"
            )
        path = resume_root / f"t{resume_from:g}.npz"
        _resume(state, path)
        checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        times = [t for t in times if t >= resume_from]
    staged = switch is not None
    if staged and (
        switch not in times
        or not 0 < switch < horizon
        or min(late_cap or 0, late_left or 0, late_right or 0) < 1
    ):
        raise ValueError(
            "the switch needs an interior physical clock and complete late-stage controls"
        )
    records = []
    active = (left, right)
    prefix_distances = []
    wall = cpu = 0.0
    for j, t in enumerate(times):
        if j:
            tic, proc = perf_counter(), process_time()
            state.step(alpha, t - times[j - 1], active)
            wall += perf_counter() - tic
            cpu += process_time() - proc
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            2**20 if sys.platform == "darwin" else 1024
        )
        records.append(
            dict(
                t=t,
                wall_s=wall,
                cpu_s=cpu,
                rss_mib=rss,
                gates=state.gates,
                swaps=state.swaps,
                gate_drop=state.gate_cut,
                range_loss=state.range_loss,
                central_discard=state.central_discard,
                seam_drop=state.seam_cut,
                seam_final=state.seam_round,
                stream_passes=state.stream_passes,
                bond=state.bond_dimension(),
            )
        )
        if staged or continuation or t == 0 or t in MARKS or t == horizon:
            path = snapshots / f"t{t:g}.npz"
            _checkpoint(state, path)
            if (
                staged
                and t <= switch
                and verify_prefix is not None
                and (verify_prefix / path.name).exists()
            ):
                from .scaling_fit_score import unpack
                from .scaling_observer import stable_distance

                previous, order = unpack(verify_prefix / path.name)
                if tuple(order) != state.order:
                    raise ValueError("prefix replay changed physical site order")
                distance = stable_distance(previous, state.tensors)
                prefix_distances.append(dict(t=t, distance=distance))
                if distance > 5e-10:
                    raise ValueError(
                        f"new profile did not reproduce the archived prefix: {distance}"
                    )
        if staged and t == switch:
            # Round-trip the signed MPS, charge bases, cut, center and PCG state.
            path = snapshots / f"t{t:g}.npz"
            _checkpoint(state, path)
            _resume(state, path)
            state.max_bond = late_cap
            state.layout = "contracted"
            if state._stream_rng is None:
                state._stream_rng = np.random.default_rng(4109)
            active = (late_left, late_right)
        if t == 0 or t in MARKS or t == horizon:
            print(t, cpu, flush=True)
    summary = dict(
        n=n,
        alpha=alpha,
        prep=prep,
        cap=cap,
        left=left,
        right=right,
        dt=dt,
        T=horizon,
        layout=layout,
        seam_factor=seam_factor,
        seam_policy=seam_policy,
        snapshots=snapshots.name,
        rows=records,
        switch=switch,
        late_cap=late_cap,
        late_left=late_left,
        late_right=late_right,
        late_layout="contracted" if staged else None,
        verified_prefix=None if verify_prefix is None else verify_prefix.name,
        prefix_distances=prefix_distances,
        resume_from=resume_from,
        resume_root=None if resume_root is None else resume_root.name,
        checkpoint_sha256=checkpoint_hash,
    )
    (OUT / f"asymmetric_scaling_{snapshots.name}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshots", type=Path)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--prep", choices=("pairs", "uniform"), default="uniform")
    ap.add_argument("--cap", type=int, default=32)
    ap.add_argument("--left", type=int, default=7)
    ap.add_argument("--right", type=int, default=3)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--horizon", type=float, default=8.0)
    ap.add_argument(
        "--layout",
        choices=("stream", "contracted", "moving", "folded"),
        default="stream",
    )
    ap.add_argument("--seam-factor", type=int, default=2)
    ap.add_argument("--seam-policy", choices=("fixed", "minimum"), default="fixed")
    ap.add_argument("--switch", type=float)
    ap.add_argument("--late-left", type=int)
    ap.add_argument("--late-right", type=int)
    ap.add_argument("--late-cap", type=int)
    ap.add_argument("--verify-prefix", type=Path)
    ap.add_argument("--resume-root", type=Path)
    ap.add_argument("--resume-from", type=float)
    args = ap.parse_args()
    run(**vars(args))
