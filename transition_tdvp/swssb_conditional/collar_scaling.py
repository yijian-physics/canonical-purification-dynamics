"""Independent continuous-time estimate of the CMI loss on two exterior collar sites."""

import argparse
import csv
from pathlib import Path
import json

import numpy as np
from scipy.special import entr

from .locality import OUT, RATES, event, parity, references
from .scaling_observer import load_sampler


TIMES = (0.5, 2.0, 8.0, 16.0)


def sample_words(n, prep, samples, seed, alpha, marks):
    rng = np.random.default_rng(seed)
    if prep == "uniform":
        words = rng.integers(2, size=(samples, n), dtype=np.uint8)
        words[:, -1] = 1 ^ np.bitwise_xor.reduce(words[:, :-1], axis=1)
    elif prep == "pairs" and n % 2 == 0:
        words = np.repeat(
            rng.integers(2, size=(samples, n // 2), dtype=np.uint8), 2, axis=1
        )
    else:
        raise ValueError("expected uniform odd or even-length dimers")
    last = 0.0
    for t in marks:
        counts = rng.poisson(n * (t - last), size=samples).astype(np.int64)
        load_sampler().advance(
            words, samples, n, alpha, counts, rng.bit_generator.random_raw()
        )
        yield words
        last = t


def histograms(words, width, batches, orientations):
    """Pool translations within a dynamical orientation; batch by whole trajectories."""
    samples, n = words.shape
    if width > n or width > 15 or samples % batches:
        raise ValueError(
            "rotation windows need valid widths and equal trajectory batches"
        )
    ids = np.zeros_like(words, dtype=np.uint16)
    # Column j labels the window whose central clock is site j.
    for delta in range(-(width // 2), width // 2 + 1):
        ids = (ids << 1) | np.roll(words, -delta, axis=1)
    batch_size = samples // batches
    out = np.empty((orientations, batches, 1 << width), dtype=np.int64)
    for j in range(orientations):
        subset = ids[:, j::orientations].reshape(batches, -1)
        for b, v in enumerate(subset):
            out[j, b] = np.bincount(v, minlength=1 << width)
        assert np.all(out[j].sum(axis=1) == batch_size * (n // orientations))
    return out


def marginal(counts, max_r, r):
    # Coarse radii trace one physical site off each side of the wider word.
    side = 1 << (max_r - r)
    k = 5 + 2 * r
    return counts.reshape(-1, side, 1 << k, side).sum(axis=(1, 3))


def measures(counts, r, ch):
    """Return parity-conditioned incoming collar CMI and its physical channel loss in nats."""
    p = np.asarray(counts, dtype=float)
    p = p / p.sum(axis=1, keepdims=True)
    batch = len(p)
    # Natural input order C_L,B_L,S,B_R,C_R; output is (batch,S,B,C).
    p = (
        p.reshape(batch, 2, 1 << r, 8, 1 << r, 2)
        .transpose(0, 3, 2, 4, 1, 5)
        .reshape(batch, 8, 4**r, 4)
    )
    post = (ch @ p.reshape(batch, 8, -1)).reshape(p.shape)

    def hc(s):
        # H(C|S,B), equal to the sum over all support configurations.
        return entr(s).sum(axis=(1, 2, 3)) - entr(s.sum(axis=3)).sum(axis=(1, 2))

    def conditional_c(s):
        return entr(s).sum(axis=(1, 2)) - entr(s.sum(axis=2)).sum(axis=1)

    h0, h1 = hc(p), hc(post)
    hq = sum(conditional_c(p[:, parity(3) == q].sum(axis=1)) for q in (0, 1))
    return np.column_stack((hq - h0, h1 - h0))


def jackknife(hist, r, ch):
    """Bias correction and standard error from independent equal-sized trajectory groups."""
    total = hist.sum(axis=0)
    full, *loo = measures(np.vstack([total, total - hist]), r, ch)
    count = len(hist)
    mean = np.mean(loo, axis=0)
    corrected = full - (count - 1) * (mean - full)
    se = np.sqrt((count - 1) / count * np.sum((loo - mean) ** 2, axis=0))
    return full, corrected, se


def exact_counts(n, center, r, p):
    w = 5 + 2 * r
    sites = [(center + j) % n for j in range(-w // 2 + 1, w // 2 + 1)]
    extra = [j for j in range(n) if j not in sites]
    return (
        p.reshape((2,) * n)
        .transpose(sites + extra)
        .reshape(1 << w, -1)
        .sum(axis=1)[None]
    )


def cases(n, alpha, prep, max_r, batches, samples, marks=TIMES, exposure=0.125):
    seed = 741593 + 193 * n + int(round(alpha * 1000)) * 23623 + (prep == "pairs")
    orientation_count = 2 if prep == "pairs" else 1
    exact = (
        iter(references(n, alpha, prep, marks))
        if n <= 16
        else iter([None] * len(marks))
    )
    ch = event(alpha, exposure)
    for t, words, p in zip(
        marks, sample_words(n, prep, samples, seed, alpha, marks), exact
    ):
        hist = histograms(words, 5 + 2 * max_r, batches, orientation_count)
        for o in range(orientation_count):
            for r in range(max_r + 1):
                h = marginal(hist[o], max_r, r)
                raw, corr, se = jackknife(h, r, ch)
                half = jackknife(h[: batches // 2], r, ch)[1]
                quarter = jackknife(h[: batches // 4], r, ch)[1]
                refs = (
                    measures(exact_counts(n, o, r, p), r, ch)[0]
                    if p is not None
                    else (None, None)
                )
                row = dict(
                    n=n,
                    alpha=alpha,
                    prep=prep,
                    center_parity=o if prep == "pairs" else "pooled",
                    t=t,
                    h=exposure,
                    r=r,
                    collar=1,
                    samples=samples,
                    batches=batches,
                    pooled_centers=int(h.sum()),
                    observed_cells=int((h.sum(axis=0) > 0).sum()),
                    total_cells=h.shape[1],
                    seed=seed,
                )
                for i, metric in enumerate(("parity_cmi", "loss")):
                    estimate, err = corr[i], se[i]
                    # Pointwise diagnostic for resolution. Independent-group error accounts
                    # for correlations between translated copies from the same trajectory.
                    # Full/half difference probes residual finite-sample bias.
                    resolution = max(
                        1.96 * err,
                        abs(half[i] - estimate),
                        abs(quarter[i] - half[i]),
                        abs(raw[i] - estimate),
                    )
                    row.update(
                        {
                            metric + "_raw": raw[i],
                            metric: estimate,
                            metric + "_se": err,
                            metric + "_quarter": quarter[i],
                            metric + "_half": half[i],
                            metric + "_resolution": resolution,
                            metric + "_resolved": int(estimate > resolution),
                            metric + "_exact": refs[i],
                        }
                    )
                yield row


def summarize(folder):
    """Validate pointwise uncertainty against exact small rings, retaining near-zero probes."""
    table = []
    for path in sorted(folder.glob("collar_scaling_n*.csv")):
        with path.open() as file:
            for r in csv.DictReader(file):
                r["standard_run"] = int(r["n"]) * int(r["samples"]) < 2**21
                table.append(r)
    groups = []
    for standard in (True, False):
        for width in range(4):
            rows = [
                r
                for r in table
                if r["loss_exact"]
                and int(r["r"]) == width
                and r["standard_run"] == standard
            ]
            if not rows:
                continue
            exact = np.array([float(r["loss_exact"]) for r in rows])
            value = np.array([float(r["loss"]) for r in rows])
            raw = np.array([float(r["loss_raw"]) for r in rows])
            res = np.array([float(r["loss_resolution"]) for r in rows])
            se = np.array([float(r["loss_se"]) for r in rows])
            err = abs(value - exact)
            groups.append(
                dict(
                    standard=standard,
                    buffer=width,
                    n=len(rows),
                    se_coverage=float((err <= 1.96 * se + 1e-14).mean()),
                    resolution_coverage=float((err <= res + 1e-14).mean()),
                    resolved=int((value > res).sum()),
                    false_positives_at_zero=int(
                        ((value > res) & (abs(exact) < 1e-12)).sum()
                    ),
                    median_corrected_abs_error=float(np.median(err)),
                    median_raw_abs_error=float(np.median(abs(raw - exact))),
                    max_corrected_abs_error=float(max(err)),
                )
            )
    summary = dict(
        rows=len(table),
        standard_rows=sum(r["standard_run"] for r in table),
        validation=groups,
    )
    (folder / "collar_scaling_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[12, 16, 32, 64, 128, 256]
    )
    parser.add_argument("--rates", nargs="+", type=float, default=RATES)
    parser.add_argument("--max-r", type=int, default=3)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument(
        "--windows",
        type=int,
        default=1 << 20,
        help="target pooled central sites per model and time",
    )
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="read existing journals and compare to exact small rings",
    )
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
        return
    if args.batches < 8 or args.batches % 4 or args.windows <= 0 or args.max_r < 0:
        raise ValueError(
            "need at least eight batches, divisible by four, and a positive sample budget"
        )
    args.output.mkdir(exist_ok=True, parents=True)
    for n in args.sizes:
        if min(n, 15) < 5 + 2 * args.max_r or n % 2:
            raise ValueError("size must support the longest collar and a dimer input")
        m = max(args.batches, round(args.windows / (n * args.batches)) * args.batches)
        for a in args.rates:
            dest = args.output / f"collar_scaling_n{n}_a{a:g}_m{m}.csv"
            temp = dest.with_suffix(".partial")
            with temp.open("w") as f:
                writer = None
                for prep in ("uniform", "pairs"):
                    for row in cases(n, a, prep, args.max_r, args.batches, m):
                        if writer is None:
                            writer = csv.DictWriter(
                                f, fieldnames=list(row), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(row)
            temp.replace(dest)
            print(dest.name, flush=True)


if __name__ == "__main__":
    main()
