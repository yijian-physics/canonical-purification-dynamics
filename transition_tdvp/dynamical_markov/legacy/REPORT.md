# Replaying the earlier S-II-P benchmarks

[Main study](../REPORT.md) · [Paired results by case](comparison.csv) · [Earlier study](../../loss_siip/REPORT.md) · [Six-site transfer tests](transfer.csv)

## Did any of the earlier benchmarks regress?

Each checkout reproduced the **27 short** and **seven extended** signed-accuracy passes. All five additional spatial pump controls also passed, including the radius of the independent reference. Across these 39 paths, the recorded errors at **1,215 scored endpoints per checkout** matched exactly, as did the step, force and solver counters. The two historical failures are separate.

| Solver and state representation | Short / through 8 | Scored points | Worst signed peak | Where |
|---|---:|---:|---:|---|
| SWSSB, physical binary tensor train | 4 / 1 | 64 | 0.006701 | 16 sites, seeded, at 8 |
| S120, Hermitian MPO | 8 / 2 | 253 | 0.007416 | 10 sites, polarized opening, at 0.01 |
| Fermion pump, Gaussian chart | 15 / 4 | 873 | 0.009745 | 256 sites, original vacuum quench, at 0.19521 |
| Fermion pump, physical MPO | 5 controls | 25 | 0.009403 upper | 16 sites, supplied at 1 |

The ring runs include seeded, edges, independent and remote-pair preparations with no parity register. The S120 runs include biased and fair dimers, a remote pair, two positive-time polarized continuations, a polarized quench with physical opening and the two dephasing rates on the long paths. The Gaussian runs use original and detuned rates, positive times, remote pairs and vacuum openings. Both pump MPO widths at 16 sites and the one-site controls at 32 and 64 sites explicitly exercise the spatial contraction routines. The largest spatial pump run has stored bond 40 and 281,920 tangent coordinates. Its worst signed distance is bounded above numerically by 0.009092.

![Replayed peak signed errors and elapsed integration times for all 39 current cases](regressions.png)

The blue points mark the candidate checkout. Orange outlines show the baseline. A coincident pair is an exact numerical match. The dashed line marks 1%. The [per-case table](comparison.csv) follows the figure order. The last two rows preserve the historical warm-start, fixed-cap failures at **0.06791** on seeded SWSSB and **0.06307** on S120 at dephasing one, already at time 0.125. These two controls contribute another 144 scored endpoints per checkout.

The [baseline](baseline/) was clean at `3381727c94cfd3f2a01093a2514509067162e342`. The [candidate](candidate/) was the research checkout before commit. [Source and output hashes](candidate/run.json) identify the code actually loaded. The only changed legacy source was the optional timing callback in [integrate.py](../../loss_siip/integrate.py), left unset on these paths. Baseline and candidate used the same original backends and controllers. Those checks establish preservation. The new dense tangent and product-space tangent are opt-in. The following experiment directly exercises the dense tangent.

## Does the new small-block tangent transfer?

We separately compared six-site cases on identical initial roots and requested physical clocks with the `EXTENDED` controller. Each solver was allowed to subdivide adaptively. We scored every accepted endpoint including each opening. SWSSB uses the same local probability tables extended to a quantum channel by reading and resampling a triple while retaining the spectator density. S120 directly contracts the original three-rail Liouvillian MPO. For the pump, we export the signed Gaussian root by occupied minors and supply the physical Jordan–Wigner jump matrices. The observers use full-word uniformization, the spin Schur channel and the independent pump mode root, respectively. The new chart has bond 64 and at most 4,096 real coordinates here. Its dense storage grows exponentially with system size.

| Input | Prior peak | Full-core peak | Prior seconds | Full-core seconds |
|---|---:|---:|---:|---:|
| SWSSB seeded | 0.000423 | 0.000112 | 0.082 (0.077–0.119) | 0.025 (0.024–0.040) |
| SWSSB pair | 0.001915 | 0.000206 | 0.285 (0.261–0.306) | 0.072 (0.056–0.088) |
| S120 biased | 0.000471 | 0.007278 | 0.706 (0.668–0.711) | 0.184 (0.161–0.202) |
| S120 pair | 0.000147 | 0.000147 | 0.323 (0.312–0.415) | 0.146 (0.142–0.159) |
| Pump vacuum | 0.000550 | 0.000553 | 0.0249 (0.0233–0.0344) | 0.175 (0.168–0.194) |
| Pump thermal | 0.0000020 | 0.0000091 | 0.0075 (0.0050–0.0083) | 0.0355 (0.0350–0.0482) |

[Three alternating repeats](transfer_timing.csv) give the median and range of setup plus evolution, including the conversion to the new chart. Observation is separate. Both spin families ran through 1. The vacuum pump started with the same signed-angle opening at 0.001 and ended at 0.5. Its thermal continuation ran from 1 to 1.5. All [134 endpoints](transfer_endpoints.csv) in the first paired runs passed the signed target. The largest negative-root weight was below $4\times10^{-13}$.

The small-block solver saved time on the four spin tests. The Gaussian pump remained 4.8 to 7.0 times faster. For the biased spin chain the speed gain came at lower accuracy. The full-core error rose from 0.000361 at 0.5 to 0.007278 at 0.625 despite the small solve residual. [Halving and quartering all checkpoint intervals](transfer_refinement.csv) reduced the peak to 0.000543 and 0.0000501. This implicates integration error. The common policy was unchanged. Retaining the existing large-system backends avoids making an exponential block solve the default.

## Timing controls on the original sizes

The replays overlapped other numerical studies on the same machine. Single wall times varied substantially despite equal force counts. We separately alternated three fresh processes per checkout on four cases. The [recorded measurements](timing.csv) below are medians and ranges of evolution seconds alone. Setup and scoring appear separately in the original-size trajectory tables. The overlapping ranges provide no clear evidence of a change in elapsed cost on these unchanged backends.

| Backend and case | Baseline | Candidate |
|---|---:|---:|
| SWSSB seeded, 16 | 0.454 (0.292–0.623) | 0.429 (0.352–0.512) |
| S120 biased, 8 | 1.261 (0.983–1.509) | 1.144 (1.077–1.203) |
| Gaussian pump pair, 64 | 0.145 (0.088–0.179) | 0.096 (0.086–0.110) |
| Spatial pump, 16, start 4, one-site | 20.36 (14.93–24.33) | 18.83 (16.95–19.99) |

## Reproduction and data checks

Run from the repository root. These commands create an isolated baseline clone and place both replays in a fresh output directory. The transfer command writes its own four tables into `legacy/`. Use a disposable clone of the study for that command to preserve recorded timings.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
old=$(mktemp -d)
out=$(mktemp -d)
git clone --no-hardlinks . "$old"
git -C "$old" switch --detach 3381727c94cfd3f2a01093a2514509067162e342
dir=transition_tdvp/dynamical_markov/legacy
python3 "$dir/replay.py" baseline --checkout "$old" --out "$out"
python3 "$dir/replay.py" candidate --out "$out"
python3 "$dir/audit.py" --out "$out"
python3 "$dir/plot.py" --out "$out"
python3 "$dir/timing.py" "$old" --out "$out"
python3 -m transition_tdvp.dynamical_markov.legacy.transfer
python3 "$dir/verify_transfer.py"
python3 -m pytest -q transition_tdvp/loss_siip
python3 -m pytest -q transition_tdvp/compact_siip "$dir"
~~~

To verify the committed tables, run `python3 "$dir/audit.py"` and `python3 "$dir/verify_transfer.py"`. The independent [audit](audit.py) specifies the expected inventory, requires every requested checkpoint and all accepted steps, and recomputes the peak, final and pass status. It checks reference radii, finite numbers, source and data hashes, and paired non-timing fields. [The original verifier](../../loss_siip/verify.py) resolves paths relative to its own `results/` directory, so it cannot verify this experiment. The [replay](replay.py) calls individual legacy case generators and blocks Python file opens under that archive.

The two replays used Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1 on arm64 macOS. All numerical libraries used one thread per process. Each manifest records peak process RSS in bytes on this system, including observers and caches, and seed 0. No Monte Carlo observer entered the comparisons. The results are numerical in double precision. Replays on different numerical libraries may disagree in near-null directions. The original tests passed (18), as did 31 compact solver tests and four new legacy checks.
