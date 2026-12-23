"""One bounded same-input Newton retry when relaxation enlarges a cut."""

from dataclasses import replace
from time import perf_counter

from .adaptive import tt
from .tensor import distance


def expensive_growth(before, after):
    """Cubic proxy for a single enlarged environment. Ignore boundaries."""
    if len(before) != len(after):
        raise ValueError("inconsistent chain lengths")
    return any(
        2 * b.shape[-1] ** 3 >= 3 * a.shape[-1] ** 3 for a, b in zip(before[:-1], after[:-1])
    )


def _merge(first, second):
    # The first result is a rejected trial, never an accepted step.
    counts = {
        "forces",
        "solves",
        "matvecs",
        "corrected",
        "iterations",
        "warm",
        "probes",
        "fallbacks",
        "misses",
        "inexact_steps",
        "adaptive_misses",
        "restarts",
        "rank_retries",
        "retries",
        "stream_calls",
        "stream_recompute",
        "stream_slices",
    }
    for key, val in first.items():
        if key in counts or key.endswith("_s"):
            second[key] = second.get(key, 0) + val
        elif key in (
            "work_rank",
            "active_dim",
            "max_dim",
            "max_res",
            "compression",
            "scratch_bytes",
            "force_cut",
            "stream_peak",
            "stream_cache",
            "sum_bytes",
            "sum_alloc",
            "potential_rank",
            "real_cache",
        ):
            second[key] = max(second.get(key, 0), val)
    second["details"] = first["details"] + second.get("details", [])
    second["retries"] += 1
    second["strict_retries"] = 1
    second["retry_trial_rank"] = first["max_rank"]
    second["retry_trial_s"] = first["seconds"]
    second["retry_trial_forces"] = len(first["details"])


def expose_once(kernel, y, op, end, *, policy, seconds=None):
    """Apply kernel once, repeating only a suspicious relaxed implicit channel.

    The second trial starts from exactly the same input and is authoritative.
    Growth surviving the stricter trial is allowed. A resource stop on retry
    reports the strict prefix only. No observer data or cross-call state.
    """
    start = perf_counter()
    path, info = kernel(y, op, end, policy=policy, seconds=seconds)
    if not (
        policy.inexact
        and info["status"] == "complete"
        and info.get("inexact_steps", 0)
        and info.get("misses", 0)
        and len(path) == 2
        and path[-1][0] == end
        and expensive_growth(y, path[-1][1])
    ):
        return path, info
    left = None if seconds is None else max(0.0, seconds - (perf_counter() - start))
    strict = replace(policy, inexact=0.0)
    replay, stats = kernel(y, op, end, policy=strict, seconds=left)
    _merge(info, stats)
    if stats["status"] == "complete":
        t = perf_counter()
        stats["retry_distance"] = distance(tt(path[-1][1]), tt(replay[-1][1]))
        stats["retry_survived"] = int(expensive_growth(y, replay[-1][1]))
        stats["probe_s"] += perf_counter() - t
    stats["seconds"] = perf_counter() - start
    if stats["steps_log"]:
        row = stats["steps_log"][-1]
        for key in (
            "forces",
            "solves",
            "retries",
            "iterations",
            "matvecs",
            "max_res",
            "compression",
            "scratch_bytes",
        ):
            row[key] = stats[key]
        row["elapsed_s"] = stats["seconds"]
    return replay, stats
