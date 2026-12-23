# Experimental record

## Provenance and reproduction

The remote `research/spatial-temporal-cmi-error` pointed to `4f9f97a822296645eac329b08bbfec2f3ef00194` when this worktree was created. [Frozen plan](data/plan.json) and [environment](data/environment.json) record the base tree, SHA-256 hashes of the physical inputs, actual schedules including gate matrices, worker and controller files, options, cutoffs and freeze time before the workers ran. [Distribution checksums](distribution.sha256) cover the final analysis and exports as well. The exploratory maxima enter only [tests](test_physics.py).

Run from the repository root with Python 3.9+, NumPy, SciPy and the repository dependencies. The plotting interpreter needs ReportLab, Pillow and pypdf. Put Poppler's `pdftoppm` on PATH. The archived render used ReportLab 4.4.10, Pillow 13.0.0, pypdf 6.21.4 and Poppler 26.11.0. Override `PYTHON` and `PDF_PY` if using separate environments.

```bash
bash transition_tdvp/noncommuting_drive/reproduce.sh check
bash transition_tdvp/noncommuting_drive/reproduce.sh fresh
```

`check` audits traces, grades, archived baselines and plot coordinates, rebuilds tables in memory and checks regenerated PDF and PNG bytes. Renderer versions matter for byte equality. `fresh` uses a new temporary directory, prints its location, compares plans, recomputes the reference, runs all workers and probes, then repeats the tests on the new results. Allow several GB of scratch and tens of minutes. Its serial execution avoids overlapping jobs. Timings and near-degenerate SVD bases can vary. For the published run we used parallel queues with one BLAS thread per process. The first S-II-P queue encountered the already launched `d40` entry after finishing `dweak`. The no-overwrite check stopped that dispatcher before it could start a duplicate. Each continuous path has one worker record. No trajectory was restarted or selected by outcome.

## Frozen numerical interfaces

[Protocol](protocol.py) · [Launch](launch.py) · [Worker](worker.py) · [Logs](data/runs/)

Each worker loads an independent, digest-checked copy of the archived `11b` or `11d` physical MPO. Workers receive local operations and numerical settings. They have no live access path in the update algorithm to reference scores, CMI or symmetry labels. The two arms use $M=25$ even for isolated calls.

- [Adaptive lift](../accumulation_control/lift.py) uses `make(y,25)` and its published `channel` and `coherent` methods. The accepted bath interval has width 3–6. Its actual location and loss are in [events](data/events.csv). Each local split caps the affected bonds at 32 and uses cutoff $3\times10^{-5}$. Untouched bonds and input conversion can exceed this cap.
- [S-II-P](../accumulation_control/siip.py) uses `Controller(25, stopping="legacy", budget="legacy")`. This is the overlap predictor with full projected midpoint corrections and the orbit backend disabled. The exposure is $-\ln(1-2p)/2$ in the interior, 20 at half mixing and zero for the identity. The physical reference always uses the stated probability. Kicks interleave the output and input indices of $U\otimes\bar U$ site by site, canonicalize the exterior and split by TT-SVD at $10^{-12}$ without a bond cap. They preserve the incoming norm.
- Costs include conversion and each attempted operation, internal proposals, retries and compression, with a 900 s wall budget per worker. Preparation, serialization, digest checks, observation and offline diagnostics are separate. Peak RSS in MiB is the process high-water mark including runtime and logging overhead. Peak bond counts stored states. Raw logs also retain internal solver telemetry. [Matched times](data/matched.csv) stop before either arm loses accuracy. The full costs in [summary](data/summary.csv) include diagnostic continuations.

## Physical reference and error

[Observer](observer.py) · [Reference logs](data/reference/) · [Dense checks](data/validation.json) · [Scores](data/scores/)

Propagate the prepared density from [the earlier independent observer](../multilayer_scaling/driven.py) in the full even spin-parity block. Both the two-bit flip and the $YZY$ term change two bits and the $ZZ$ term is diagonal. The observer verifies gate parity before restriction. It measures trace, Hermiticity, negativity and the residual of the positive spectral square root. At $N=9$, full-spin propagation over 20 maps and four kicks at each coupling agrees within $1.39\times10^{-8}$ in root norm and $4.5\times10^{-15}$ nats in bath loss. On the five-spin vacuum at half mixing, exchanging the pulse on 0–2 with the map on (2,4) gives a density difference of $1/\sqrt2$ in Frobenius norm at both couplings. Every positive-probability layer contains a nonstationary bath event.

For $A=\{j,j+2\}$, the clamped contiguous interval $W_w$ starts at $\min(\max(0,j-\lfloor(w-3)/2\rfloor),11-w)$. Set $B=W_w\setminus A$ and $C$ to the exterior. Bath maps preserve the $BC$ and $B$ marginals. Thus the pre-minus-post CMI equals $\Delta S_{\rm whole}-\Delta S_{W_w}$ for post-minus-pre entropy increments. The observer checks the four-entropy expression for every map and computes that expression directly on the fixed central pair for each kick. Negative kick loss means CMI increased.

A small path has every bath upper bound at most $10^{-4}$ nats. A large layer has at least one lower bound of 0.1 nats or more. [Layers](data/layers.csv) retain the maximizing left endpoint and all sites compatible with the radii. Binary mixing adds at most $h_2(p)$ to whole-system entropy and cannot lower the window entropy, so the weak-path bound is $2.82448\times10^{-5}$ nats rounded upward. [Archive checks](archive.py) cover six compatible controls and both parent distributions.

[Grading](grade.py) uses the unaligned distance $d=\lVert Y-\sqrt\rho\rVert_F$ on the entire spin space. The interval is $[\max(0,d-r-g),d+r+g]$ with $g=2\times10^{-6}$. The inherited empirical allowances are $r=2\times10^{-7}$ for roots and $10^{-10}$ nats for loss. The allowances reflect numerical validation and carry no rigorous interval guarantee. A lower endpoint at least 0.01 is a miss and a straddling interval is uncertain. Refused outputs have no grade. Event −1 is the common input and 0 is conversion. Kicks at 6, 12, 18 and 24 belong to the preceding sweep and leave bath count $k$ unchanged. All 562 grades agree within $4.1\times10^{-13}$ under [a second contraction](data/replay.json).

## Isolating the source of error

[Kick checks](data/kicks.csv) record exact conjugation of each incoming approximation, the actual output displacement, squared discarded weight and a matched one-step replay with the lift split on the same input. Replaying the lift in paired coordinates changes its raw grades by at most $8.5\times10^{-12}$. The largest difference between output tensors in physical norm is $2.61\times10^{-6}$ at `dzero` event 12. The accurate S-II-P split differs from exact conjugation by less than $10^{-13}$. Bath `pre_tail` is the last S-II-P incoming sum of squared tails, `pre_shift` and `compression` are norm distances. Blank entries indicate inapplicable quantities.

[Fresh probes](fresh.py) take the union of later layer maxima at widths four and six after a failed layer, breaking exact ties by earliest event. TT-SVD reconstructs each physical pre-map root to within $4.35\times10^{-8}$. The identity bath has tied zero losses. These 22 independent probes have separate logs and timings. They never replace continuous grades.

[Post-hoc rank checks](tails.py) matricize each exact post-kick root on both cuts through the pulse. The Frobenius norm of the discarded singular spectrum is the smallest possible single-cut error at that rank. The distance to this set changes by at most the root uncertainty. Different cuts' minima need not be attainable together. This diagnostic explains the observed rank obstruction without feeding spectral information to either worker.
