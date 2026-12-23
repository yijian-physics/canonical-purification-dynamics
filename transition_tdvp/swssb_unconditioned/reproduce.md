# Reproducing the SWSSB comparison

Use the repository root with Python, NumPy, SciPy, Matplotlib and pytest. The runs used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4 with one BLAS thread requested. To keep the published files intact, run the following in a fresh output directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$(mktemp -d)"
python3 -m transition_tdvp.swssb_unconditioned.study diagnostics --out "$out"
python3 -m transition_tdvp.swssb_unconditioned.study grid --out "$out"
python3 -m transition_tdvp.swssb_unconditioned.widths --out "$out"
python3 -m transition_tdvp.swssb_unconditioned.distant_pair --out "$out"
python3 -m transition_tdvp.swssb_unconditioned.long_time --out "$out"
python3 -m transition_tdvp.swssb_unconditioned.mps_study --out "$out"
python3 -m transition_tdvp.swssb_unconditioned.figure --out "$out"
printf '%s\n' "$out"
```

Omitting `--out` writes into [results](results). The dense calculations scale exponentially in the ring size. The MPS calculations use the same [gate construction](lift.py), an independent [tensor contraction](plain_mps.py) and a [sampled observer](sampler.py). The dedicated `mps_study --refinement-only` option reruns just the two refined endpoints. The Python module name includes the full `transition_tdvp.swssb_unconditioned.` prefix as above.

## Data guide

| Generator | Files and coverage |
|---|---|
| [study diagnostics](study.py) | [locality.csv](results/locality.csv) contains 3,000 one-clock observations on even sizes 8–16, five rates, times 0, .25, 1, 2, 4 and 8, and every symmetric triple buffer with a nonempty exterior. Both dimer center types are included. |
| [study grid](study.py) | [summary.csv](results/summary.csv) and [trajectories.csv](results/trajectories.csv) share a `case` ID. The 462 trajectories have 14,382 endpoints. `peak_one` covers time 0 to 1. `peak` covers the stated horizon. `negative` is the norm of the negative part of the signed amplitude. `magnitude` scores the entrywise absolute value instead. |
| [widths](widths.py) | [widths.csv](results/widths.csv) has 576 trajectories on 8–16 sites. Plane scans continue through the full ring. Polar scans stop at first success. [seeded_locality.csv](results/seeded_locality.csv) adds 375 observations on the original ensemble. |
| [distant_pair](distant_pair.py) | [pair_widths.csv](results/pair_widths.csv) has 300 attempts and [pair_locality.csv](results/pair_locality.csv) has 375 observations. Failed attempts can stop at the first completed interval. `last_t` gives the horizon actually scored. The exact first-event minimum appears only at time zero. |
| [long_time](long_time.py) | [long_time.csv](results/long_time.csv) includes 54 trajectories of 33 endpoints each. The time column `total_cpu_s` repeats the full evolution cost on each row of a trajectory. Width-nine product and biased-seed trajectories overlap the grid as a check. |
| [mps_study](mps_study.py) | [mps.csv](results/mps.csv) includes 16 trajectories of nine observations each. [mps_refinement.csv](results/mps_refinement.csv) repeats two trajectories and scores the terminal state with finer population references. |
| [figure](figure.py) | [comparison.png](results/comparison.png) reads saved data and performs no additional evolution. |

The dense observer uses Poisson uniformization on the full word space, with a geometric tail cutoff of $10^{-30}$ in population mass per internal interval. This controls the truncation of the positive series. It excludes floating-point roundoff. The CMI uses a relative-entropy sum to reduce cancellation. The CMI **loss** is a difference and may be negative by roundoff. The diagnostic `best_frozen_buffer` fits the entire joint root at each buffer word by orthogonal Procrustes. Nearly null singular directions can give errors of order $10^{-9}$ in the distance even for essentially exact fits. Compare **squared** distances near zero. The largest excess of the computed optimum over either fitted squared error is below $5\times10^{-17}$.

## MPS sampling

The signed state is normalized in Euclidean norm. The two independently propagated population trains use the linear physical kernel with no root fit, each normalized in Euclidean norm between gates and converted to probabilities by linear conditional sampling. They share the local channel definition but have distinct caps and steps. No observer changes a gate.

At each observation take half the samples from $x^2$ and half from $p$. For each word, estimate the squared distance with weight

$$
w=\frac{2(x-\sqrt p)^2}{x^2+p}.
$$

The code evaluates this quantity using signed log magnitudes. The two strata contribute independently to the variance of the combined mean. The reported interval applies two standard errors to the **squared** estimate, clips its lower end at zero, and takes square roots. It is a pointwise sampling diagnostic. It excludes systematic reference error, rare missed events and simultaneous coverage of maxima over time. We use 8,192 samples at intermediate times and 32,768 at time 1. The extra refinement uses 65,536. The CSV includes all seeds.

`coarse_*` and `fine_*` compare the root to the indicated population reference. `reference_*` compares the two population roots directly. `gate_cut` and `seam_cut` accumulate local squared SVD losses and are not global error bounds. Linear population truncation can yield negative conditional masses. The sampler clips them to zero, uses a balanced fallback for zero prefixes and counts material repairs. In the coarser comparison for the biased plane runs at .05, the 32-site endpoint had one clip. The 64-site run had six at .875, then 345 and 192 zero prefixes at 1. All fine and refinement comparisons had zero such repairs.

Timing columns exclude independent scoring and use process CPU seconds. Timings, Monte Carlo realizations under different numerical libraries, and singular-vector bases can vary between runs. The checksum manifests cover the published bytes.

## Verification

```sh
python3 -m pytest -q transition_tdvp/swssb_unconditioned
python3 -m transition_tdvp.adaptive_stabilized.regression
(cd transition_tdvp/swssb_unconditioned && shasum -a 256 -c results/SHA256SUMS)
(cd transition_tdvp/local_lift_comparison && shasum -a 256 -c results/SHA256SUMS)
```

The [repository test log](results/regression.txt) includes 802 passing tests and four executable checks. The 70 tests for this study include independent generator construction, root mapping, wrapped tensor updates, sign reversal, full-width convergence, the distant-pair lower bound, consistency of all published trajectories and the one-clock bounds on all 3,750 diagnostic rows.
