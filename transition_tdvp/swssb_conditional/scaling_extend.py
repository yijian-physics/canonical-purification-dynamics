"""Continue an offline linear population TT after a validated tensor checkpoint."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from .scaling_fit_score import unpack
from .scaling_observer import OUT, stable_distance
from .scaling_reference import advance_population
from .tensor import ConditionalRing, _geometry


def restore(file, cap, prep):
    cores, order = unpack(file)
    n = len(cores)
    state = ConditionalRing(n, cap, prep, layout="folded")
    if tuple(order) != state.order:
        raise ValueError("expected a folded population reference checkpoint")
    q = [np.zeros(1, dtype=np.int8)]
    for core in cores:
        dl, _, dr = core.shape
        rows = (q[-1][:, None] ^ np.array([0, 1], dtype=np.int8)).ravel()
        mat = core.reshape(2 * dl, dr)
        strongest = np.argmax(abs(mat), axis=0)
        right = rows[strongest]
        if (
            np.any(mat[strongest, np.arange(dr)] == 0)
            or np.max(abs(mat[rows[:, None] != right[None, :]]), initial=0.0) > 1e-12
        ):
            raise ValueError("checkpoint has mixed parity on its virtual bonds")
        q.append(right)
    # advance_population ends on centre 0's physical triple; _split leaves
    # the orthogonality centre at the right end of its folded storage block.
    _, end, _, _ = _geometry(state.order, n - 1, 3)
    center = end - 1
    residue = 0.0
    for j, core in enumerate(cores):
        if j < center:
            flat = core.reshape(-1, core.shape[-1])
            g = flat.T @ flat
        elif j > center:
            flat = core.reshape(core.shape[0], -1)
            g = flat @ flat.T
        else:
            continue
        residue = max(residue, float(np.max(abs(g - np.eye(len(g))))))
    if residue > 2e-10 or abs(np.linalg.norm(cores[center]) - 1) > 1e-10:
        raise ValueError(f"checkpoint has incompatible canonical gauge: {residue:g}")
    state.tensors, state.q, state.center = cores, q, center
    return state, residue


def advance(state, alpha, start, end, dt):
    t = start
    while t < end:
        step = min(end - t, dt)
        advance_population(state, alpha, step)
        t = end if step == end - t else t + step


def run(source, dest, n, alpha, prep, cap, dt, start, horizon, grid, validation):
    if not (0 <= validation < start < horizon and dt > 0 and grid > 0):
        raise ValueError("invalid validation time, physical clocks or integration step")
    files = {float(f.stem[1:]): f for f in source.glob("t*.npz")}
    next_t = min(t for t in files if t > validation)
    tick, pcpu = perf_counter(), process_time()
    check, check_gauge = restore(files[validation], cap, prep)
    if check.n != n:
        raise ValueError("input length does not match requested system")
    advance(check, alpha, validation, next_t, dt)
    exact, _ = unpack(files[next_t])
    diff = stable_distance(check.tensors, exact)
    if diff > 1e-8:
        raise ArithmeticError(
            f"independent population restart changed an archived solution by {diff:g}"
        )
    state, gauge = restore(files[start], cap, prep)
    dest.mkdir(parents=True, exist_ok=True)
    clocks = [start]
    while clocks[-1] < horizon:
        clocks.append(min(clocks[-1] + grid, horizon))
    for j, t in enumerate(clocks):
        if j:
            advance(state, alpha, clocks[j - 1], t, dt)
        np.savez(dest / f"t{t:g}.npz", *state.tensors, order=state.order)
    data = dict(
        source=source.name,
        destination=dest.name,
        n=n,
        alpha=alpha,
        prep=prep,
        cap=cap,
        dt=dt,
        start=start,
        horizon=horizon,
        grid=grid,
        validation=validation,
        checked_to=next_t,
        validation_density_tt_difference=diff,
        validation_canonical_defect=check_gauge,
        start_canonical_defect=gauge,
        clocks=clocks,
        seconds=perf_counter() - tick,
        cpu_s=process_time() - pcpu,
    )
    out = OUT / f"scaling_extension_{dest.name}.json"
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(out.name, diff, data["cpu_s"], flush=True)


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("source", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("n", type=int)
    a.add_argument("alpha", type=float)
    a.add_argument("prep")
    a.add_argument("cap", type=int)
    a.add_argument("dt", type=float)
    a.add_argument("--start", type=float, default=8.0)
    a.add_argument("--horizon", type=float, default=12.0)
    a.add_argument("--grid", type=float, default=0.25)
    a.add_argument("--validation", type=float, default=4.0)
    run(**vars(a.parse_args()))
