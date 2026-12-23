"""Physical schedule and signed scoring for the spatial candidate. Run as a module."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import resource
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from ..dynamical_markov.model import TC, TIMES, X, generator, terms
from .crossing_reference import GUARD, score

OUT = Path(__file__).with_name("crossing_data")


def save(path, rows):
    if not rows:
        return
    text = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    wr = csv.DictWriter(text, fieldnames=keys, lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    data = text.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def scalar(r):
    return {k: v for k, v in r.items() if np.isscalar(v)}


def anchors(n, until):
    clocks = [t for t in TIMES if t < until]
    if until > 1.2:
        clocks.extend(t for t in [2.0, np.log((n - 1) // 2) / 0.6, 4.0, 6.0] if 1.2 < t < until)
    return [0.0, *sorted(set(clocks)), until]


def exposure(t, limit):
    r = 2.0 * np.exp(-t) - 1.0
    return (limit if abs(r) < 1.0e-14 else -0.5 * np.log(abs(r))), r < -1.0e-14


def flip(y, op):
    out = y.copy()
    for i, a in op.items():
        out[i] = np.kron(a, a.conj()) @ y[i]
    return out


def output(path, summary, groups):
    for tag, rows in groups.items():
        ext = ".csv.gz" if tag in ("steps", "calls", "probe_steps") else ".csv"
        save(path / (tag + ext), rows)
    if summary:
        save(path / "summary.csv", [summary])


def collect(tag, stats, states, runtime, t, k, det, rows, logs):
    """Evaluate already accepted steps. Do not feed scores back into a solve."""
    start = perf_counter()
    n = tag["n"]
    V = tag["V"]
    phase = "B" if k >= 0 else "A"
    log = stats["steps_log"]
    if len(log) != len(states) - 1:
        raise ValueError(f"{len(log)} logs vs {len(states)} accepted+start")
    block = []
    for i, (s, y) in enumerate(states):
        clock = t if k >= 0 else s
        u = s if k >= 0 else 0.0
        final = i == len(states) - 1 and stats["status"] == "complete" and k >= 0 and det is None
        point = dict(phase=phase, t=clock, k=k, idx=i, u=u, det=0, final=int(final))
        info = scalar(log[i - 1]) if i else {}
        out = score(y, V, clock, k, u, False, final)
        out["ranks"] = " ".join(str(v.shape[-1]) for v in y[:-1])
        block.append({**info, **point, **out})
    if det is not None and stats["status"] == "complete":
        block.append(
            dict(
                phase=phase,
                t=t,
                k=k,
                idx=len(states),
                u=states[-1][0],
                det=1,
                final=1,
                **score(det, V, t, k, states[-1][0], True, True),
            )
        )
    elapsed = perf_counter() - start
    logs.append(
        dict(
            **scalar(stats),
            phase_id=phase,
            n_site=n,
            time_id=t,
            k_id=k,
            measured_s=runtime,
            observer_s=elapsed,
            accepted=len(states) - 1,
        )
    )
    rows.extend(block)
    return block


def summarize(tag, rows, logs, clocks, channels, spent, status, seconds, until, limit):
    observed = [x for x in rows if x["phase"] == "A" or x["idx"] > 0]
    if not observed:
        return dict(**tag, status=status, total_s=spent, passed=False)
    a = [x for x in rows if x["phase"] == "A"]
    b = [x for x in rows if x["phase"] == "B"]
    common = [x["error"] for x in a if x["t"] in clocks] + [x["final"] for x in channels]
    peak = max(rows, key=lambda r: r["error"])
    first = next((r for r in observed if r["error"] + r["delta"] >= 0.01), None)
    u = max(x["error"] + x["delta"] for x in rows)

    def maximum(name):
        return max((x.get(name, 0.0) for x in logs), default=0.0)

    def total(name):
        return sum(x.get(name, 0.0) for x in logs)

    return dict(
        **tag,
        until=until,
        seconds_budget=seconds,
        half_mix=limit,
        status=status,
        backend="+".join(sorted({b for x in logs for b in x["backend"].split("+")})),
        reached=a[-1]["t"],
        layers=len(channels),
        accepted=len(observed) - 1,
        a_peak=max(x["error"] for x in a),
        a_final=a[-1]["error"],
        b_peak=max((x["error"] for x in b), default=""),
        b_final=channels[-1]["final"] if channels else "",
        common=max(common),
        peak=peak["error"],
        peak_phase=peak["phase"],
        peak_t=peak["t"],
        peak_k=peak["k"],
        peak_u=peak["u"],
        upper=u,
        first_loss=first["t"] if first else "",
        loss_kind=("uncertain" if first["quality"] == "split bound" else "failed") if first else "",
        passed=status == "complete" and u < 0.01,
        drift=max(x["drift"] for x in rows),
        skew=max(x["skew"] for x in rows),
        negative=max((x["negative"] for x in rows if x["negative"] != ""), default=""),
        bond=max(x["bond"] for x in rows),
        a_s=logs[0]["measured_s"],
        b_s=spent - logs[0]["measured_s"],
        total_s=spent,
        observer_s=total("observer_s"),
        rss_mib=rss(),
        **{
            k: maximum(k)
            for k in [
                "max_dim",
                "max_rank",
                "work_rank",
                "max_res",
                "compression",
                "post_abs",
                "post_res",
                "missing",
                "retained",
                "force_cut",
            ]
        },
        **{
            k: total(k)
            for k in [
                "forces",
                "solves",
                "corrected",
                "iterations",
                "predict_s",
                "rank_retries",
                "rank_growth",
                "probe_s",
                "probes",
                "misses",
                "retries",
                "setup_s",
                "solve_s",
                "source_s",
                "retract_s",
                "opening_s",
                "deterministic_s",
            ]
        },
    )


def candidate(n, V, policy, mode, trial, until, seconds, spin_only, limit, path, join_repeats):
    from ..compact_siip.adaptive import evolve, expose

    tag = dict(n=n, V=V, mode=mode, trial=trial)
    clocks = anchors(n, until)
    rows = []
    logs = []
    channels = []
    probes = []
    probe_steps = []
    groups = dict(steps=rows, calls=logs, layers=channels, probes=probes, probe_steps=probe_steps)
    tick = perf_counter()
    H, L = terms(n, V)
    states, stats = evolve(
        None, clocks, generator(n, H, L), policy=policy, strings=(H, L), seconds=seconds
    )
    spent = perf_counter() - tick
    status = stats["status"]
    block = collect(tag, stats, states, spent, until, -1, None, rows, logs)
    if not spin_only and status == "complete":
        billed = 0.0
        future = {}
        for index, (t, ya) in enumerate(states):
            if t not in TIMES:
                continue
            spin_s = float(block[index]["elapsed_s"])
            start = perf_counter()
            z = [a.copy() for a in ya]
            layer_s = perf_counter() - start
            layer_rows = []
            for k, j in enumerate(range(0, n - 1, 2)):
                if spent + layer_s >= seconds:
                    status = "budget"
                    break
                tick = perf_counter()
                stop, det = exposure(t, limit)
                op = {j: X, j + 2: X}
                bpath, info = expose(z, op, stop, policy=policy, seconds=seconds - spent - layer_s)
                status = info["status"]
                z = bpath[-1][1]
                info["deterministic_s"] = 0.0
                if det and status == "complete":
                    det_tick = perf_counter()
                    z = flip(z, op)
                    info["deterministic_s"] = perf_counter() - det_tick
                runtime = perf_counter() - tick
                layer_s += runtime
                br = collect(tag, info, bpath, runtime, t, k, z if det else None, rows, logs)
                layer_rows.extend(br)
                if status != "complete":
                    break
            spent += layer_s
            billed += layer_s
            if status != "complete":
                break
            channels.append(
                dict(
                    t=t,
                    spin_s=spin_s,
                    layer_s=layer_s,
                    standalone_s=spin_s + layer_s,
                    amortized_s=spin_s + billed,
                    peak=max(x["error"] for x in layer_rows),
                    final=layer_rows[-1]["error"],
                    steps=sum(x["idx"] > 0 and not x["det"] for x in layer_rows),
                )
            )
            print("layer", tag, t, channels[-1]["peak"], layer_s, flush=True)
            if join_repeats and t in (0.001, TC):
                before = max(a["pair_error"] for a in block[: index + 1] + layer_rows) + 2 * GUARD
                future[t] = (z, 2 * (spin_s + layer_s), before)
        if future:
            from .bridge import run as bridge

            for t, (z, prep, before) in future.items():
                records, steps = bridge(n, V, t, z, prep, before, policy, join_repeats, seconds)
                probes.extend(records)
                probe_steps.extend(steps)
    summary = summarize(tag, rows, logs, clocks, channels, spent, status, seconds, until, limit)
    output(path, summary, groups)
    modules = Path(__file__).parent.parent / "compact_siip"
    files = [
        modules / name for name in ("adaptive.py", "orbit.py", "site.py", "tiles.py", "defect.py")
    ]
    sources = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (path / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    path.mkdir(parents=True, exist_ok=True)
    (path / "policy.json").write_text(json.dumps(vars(policy), indent=2, default=str) + "\n")
    print(summary, flush=True)
    return summary


def frozen(n, trial, path):
    """Fresh fixed-rank control. Recheck all steps, including bath prefixes."""
    from ..dynamical_markov.spatial_crossing import RUNS, observe, run, summary

    cfg = RUNS["standard"]
    data = run(n, cfg)
    rec = summary(n, cfg, data)
    tick = perf_counter()
    history, layers, probes = observe(n, cfg, data)
    output(path, None, dict(steps=history, layers=layers, residual=probes))
    errs = [x["error"] for x in history]
    rec.update(
        backend="frozen",
        trial=trial,
        peak=max(errs),
        passed=max(errs) + GUARD < 0.01,
        observer_s=perf_counter() - tick,
    )
    output(path, rec, {})
    print(rec, flush=True)


def main():
    from ..compact_siip.adaptive import Policy

    def check_archive(event, args):
        if event == "open" and isinstance(args[0], str):
            x = Path(args[0]).absolute()
            if (
                x.suffix in (".csv", ".json", ".gz")
                and x.is_relative_to(OUT.parent.parent)
                and not x.is_relative_to(OUT)
            ):
                raise AssertionError(f"archive opened by crossing runner: {x}")

    sys.addaudithook(check_archive)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("V", type=float, choices=(0.0, 0.5))
    p.add_argument("--seconds", type=float, default=180.0)
    p.add_argument("--until", type=float, default=1.2)
    p.add_argument("--policy", type=json.loads, default={})
    p.add_argument("--mode", default="pilot")
    p.add_argument("--limit", type=float, default=9.0)
    p.add_argument("--spin-only", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--bridges", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    policy = Policy(**args.policy)
    n = args.n
    if args.paired and (args.V != 0.0 or n < 17 or args.spin_only or args.until != 1.2):
        p.error("paired mode expects V=0 scaling clocks")
    count = args.bridges if args.bridges is not None else (1 if args.mode == "pilot" else 3)
    if n not in (5, 7) or args.spin_only:
        count = 0
    root = args.out or (
        Path(tempfile.gettempdir()) / "spatial-crossing-pilot" if args.mode == "pilot" else OUT
    )
    for trial in range(3 if args.paired else 1):
        methods = ["candidate", "frozen"] if args.paired else ["candidate"]
        for method in methods if trial % 2 == 0 else methods[::-1]:
            path = root / f"{args.mode}_{method}_{n}_{args.V:g}_{trial}"
            if method == "frozen":
                frozen(n, trial, path)
            else:
                candidate(
                    n,
                    args.V,
                    policy,
                    args.mode,
                    trial,
                    args.until,
                    args.seconds,
                    args.spin_only,
                    args.limit,
                    path,
                    count,
                )


if __name__ == "__main__":
    main()
