"""Profile force contractions and Frobenius distances on saved physical roots."""

import argparse
import gc
import json
import tracemalloc
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from factor_tdvp.tangent_solver import tn

from ..general_offcritical.mpo import GeneratorSource
from ..general_offcritical.spin import generator_cores
from ..pump_scaling.kernels import make_space, round_root, sylvester_action
from ..pump_scaling.resume import load_root
from ..unified_siip.spin import projected_source
from .action import InsertionAction
from .real_action import RealAction
from .tensor import distance


def measure(build, repeats=5):
    start = perf_counter()
    call = build()
    setup = perf_counter() - start
    call()
    durations = []
    cpu = []
    for _ in range(repeats):
        start = perf_counter()
        t_cpu = process_time()
        value = call()
        cpu.append(process_time() - t_cpu)
        durations.append(perf_counter() - start)
    del call
    gc.collect()
    tracemalloc.start()
    call = build()
    call()
    allocated = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return value, {
        "prepare_s": setup,
        "median_call_s": float(np.median(durations)),
        "median_cpu_s": float(np.median(cpu)),
        "peak_alloc_mib": allocated / 2**20,
    }


def profile_distance(snapshots):
    """Compare explicit direct-sum QR with streamed QR for the same root pair."""
    results = []
    names = ("cap24_n16_g1_t1.0.npz", "cap24_n32_g1_t1.0.npz", "pruned_n64_g1_t1.0.npz")
    for name in names:
        _, a = load_root(snapshots / name)
        b, _ = round_root(a, 12)
        entry = {
            "n": a.n,
            "file": name,
            "a_bond": a.bond_dimension(),
            "b_bond": b.bond_dimension(),
        }
        for label, operation in (("explicit", tn.distance), ("stream", distance)):
            value, timing = measure(partial(partial, operation, a, b), repeats=6)
            entry[label] = {
                "median_cpu_s": timing["median_cpu_s"],
                "peak_alloc_mib": timing["peak_alloc_mib"],
                "distance": value,
            }
        if not np.isclose(
            entry["explicit"]["distance"],
            entry["stream"]["distance"],
            rtol=1e-12,
            atol=1e-15,
        ):
            raise ArithmeticError(f"distance mismatch on {name}")
        results.append(entry)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--source", action="store_true", help="Compare projected source contractions"
    )
    modes.add_argument(
        "--distance",
        action="store_true",
        help="Compare explicit and streamed root distances",
    )
    p.add_argument("--output", type=Path, help="Write the profile to this JSON path")
    args = p.parse_args()
    here = Path(__file__).parent
    if args.distance:
        results = profile_distance(here.parent / "pump_scaling/results")
        filename = "profile_distance.json"
    else:
        results = profile_contractions(here, args.source)
        filename = "profile_source.json" if args.source else "profile_action.json"
    dest = args.output or here / "results" / filename
    dest.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


def contraction_builders(source, x, space, v):
    if source:
        from .source import FactorizedSource

        # Compare the same S120 generator on an arbitrary Hermitian root.
        generator = generator_cores(x.n, 1.0)

        def build(factory):
            return partial(factory(generator), x, space)

        return [
            ("dense_rails", partial(build, GeneratorSource)),
            ("spin_direct", partial(partial, projected_source, x, space, 1.0)),
            ("factorized", partial(build, FactorizedSource)),
        ]

    def build(factory):
        return partial(factory(space, x), v)

    return [
        ("decoded", partial(build, sylvester_action)),
        ("insertions", partial(build, InsertionAction)),
        ("real", partial(build, RealAction)),
    ]


def profile_contractions(here, source):
    results = []
    for n, cap, name in [
        (16, 6, "cap24_n16_g1_t1.0.npz"),
        (16, 16, "cap24_n16_g1_t1.0.npz"),
        (32, 16, "cap24_n32_g1_t1.0.npz"),
    ]:
        _, raw = load_root(here.parent / "pump_scaling/results" / name)
        x = round_root(raw, cap)[0]
        space = make_space(x)
        v = np.random.default_rng(215).normal(size=space.dimension)
        entry = {
            "n": n,
            "cap": cap,
            "dimension": space.dimension,
            "snapshot": name,
            "decoded_max_rank": max(cut[-1].stop for cut in space.frame._cuts),
            "insertion_max_rank": max(min(shape) for shape in space.frame.shapes),
        }
        baseline = None
        methods = contraction_builders(source, x, space, v)
        for label, build in methods:
            value, timing = measure(build)
            if baseline is None:
                baseline = value
            diff = float(np.linalg.norm(value - baseline) / np.linalg.norm(baseline))
            if diff > 5e-10:
                raise ArithmeticError(f"mismatch {label}: {diff}")
            entry[label] = dict(timing, relative_difference=diff)
        results.append(entry)
    return results


if __name__ == "__main__":
    main()
