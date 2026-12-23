# Single-channel support bounds on the ring

These [offline probes](data/optima.csv) isolate the best possible spatial support from the implemented marginal fit and from the discrepancy of a connected incoming root. Each map uses the ordered incoming and outgoing **positive principal roots** of the physical trajectory. No probe feeds back to either solver.

## Computing the optimum

Let $A$ denote the one- or two-site channel support. For every consecutive proper window $W$ containing $A$, unfold the two roots into matrices $X,Z$ with the doubled $W$ legs on the rows and all other legs on the columns. Any doubled unitary on $W$ acts by left multiplication. The best error satisfies

$$
d_*^2=\min_{U^\dagger U=I}\|UX-Z\|_F^2
=\|X\|_F^2+\|Z\|_F^2-2\|ZX^\dagger\|_* .
$$

For wide windows take separate thin QR decompositions $X=Q_xR_x$ and $Z=Q_zR_z$. The nonzero singular values of $ZX^\dagger$ equal those of $R_zR_x^\dagger$. An optimal unitary between the two frames extends to their orthogonal complements. We evaluate the minimizing residual directly from the reduced polar fit. This avoids forming the full doubled-window gate and subtracting nearly equal norms. Numerical singular vectors in nearly null directions can still change tiny residuals. In the twentieth layer of A at ten spins we observed fluctuations around $10^{-8}$ on near-stationary maps. The CSV reports central estimates and the sum of the two root allowances. The automated checks allow this uncertainty for nesting and agreement with a fitted upper bound.

We propagate the reference density from the prepared root and recompute selected roots in double precision, checking each against the saved independent target within its storage allowance. This avoids injecting float32 checkpoint noise into the weakly regularized polar fit. For each placement the entropy gain on the whole state minus that on $W$ gives the CMI loss in nats. The observer's standard and asymmetric values are checked against these independently contracted windows.

The scan includes the first channel of complete layers 1, 6 and 20 for every input at 8 and 10 spins. The integer fields `before` and `after` count buffer sites on either side of $A$ in physical ring order. The field `left` is the first site of $W$, and `omitted` identifies the single exterior site at width $N-1$. A minimum over placements should compare the same window in the loss and error columns. Comparing a minimum over losses with a separately optimized minimum over errors can change the tested partition.

## Fitted gates

Rows for the trial widths add four distinct quantities. The prediction fits the same regularized polar factor as the solver. For this diagnostic only, it uses a direct partial trace of the exact input density on the prescribed context.

- `fit` is the distance on the training context.
- `pre` is the global distance after applying the fitted gate to the exact incoming root, before any split.
- `post` is the global distance after applying the same gate to an MPO reconstruction of the exact input, with the solver's seam routing, truncations and normalization. The conversion target is $10^{-10}$. The total gate-and-routing discarded-norm budget is $7\times10^{-4}$.
- `compression` measures the distance from this compressed output to the uncompressed proposal. It includes the tiny input conversion discrepancy and any routing loss. It can move the output toward or away from the target.

One-step oracle error, exact-input fitted error and connected trajectory error answer different questions. A failure on the connected path need not imply a one-step support obstruction.

## Why omitting just one site is decisive

Every proper support containing $A$, even a disconnected one, misses a site outside $A$. Its gate embeds by identity into the ring window omitting that one site. Therefore the minimum across all admissible omitted sites is the best possible single-unitary error on any proper support. A large **maximum** alone would not suffice. This test does not constrain a sequence of gates whose union spans the ring.

The first channel gives a sharp distinction. The table scans every allowed omitted site. Entries under $d_*$ are percentages of the normalized global root norm. Differences below 0.00005% are grouped together to reflect the conservative observer allowance. Loss extrema are in nats and reported independently of the distance extrema.

| Bath | $N$ | $J$ | $\eta$ | Minimum $d_*$ | Maximum $d_*$ | Minimum loss | Maximum loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 8 | 0.0 | 0.0 | <0.00005% | <0.00005% | <1e−12 | <1e−12 |
| B | 8 | 0.0 | 0.0 | <0.00005% | <0.00005% | <1e−12 | <1e−12 |
| A | 8 | 0.0 | 0.9 | 27.01288% | 27.01288% | 0.32457 | 0.32457 |
| B | 8 | 0.0 | 0.9 | 27.01288% | 27.01288% | 0.32457 | 0.32457 |
| A | 8 | 0.5 | 0.0 | <0.00005% | 0.13821% | 1.322e-08 | 0.0018878 |
| B | 8 | 0.5 | 0.0 | <0.00005% | 0.32697% | 5.8837e-08 | 0.0040575 |
| A | 8 | 0.5 | 0.9 | 28.15844% | 28.19361% | 0.34016 | 0.34229 |
| B | 8 | 0.5 | 0.9 | 29.58301% | 29.59840% | 0.35361 | 0.35762 |
| A | 10 | 0.0 | 0.0 | <0.00005% | <0.00005% | <1e−12 | <1e−12 |
| B | 10 | 0.0 | 0.0 | <0.00005% | <0.00005% | <1e−12 | <1e−12 |
| A | 10 | 0.0 | 0.9 | 27.01648% | 27.01648% | 0.32462 | 0.32462 |
| B | 10 | 0.0 | 0.9 | 27.01648% | 27.01648% | 0.32462 | 0.32462 |
| A | 10 | 0.5 | 0.0 | <0.00005% | 0.14073% | 9.8463e-11 | 0.0019105 |
| B | 10 | 0.5 | 0.0 | <0.00005% | 0.33389% | 7.2921e-10 | 0.0041314 |
| A | 10 | 0.5 | 0.9 | 28.13109% | 28.16636% | 0.33981 | 0.34196 |
| B | 10 | 0.5 | 0.9 | 29.53299% | 29.54668% | 0.35303 | 0.35711 |

For the parity-biased inputs even the most favorable proper support gives a first-step error above 27%. Every first-step fitted gate from these inputs also misses, with 28.80–31.21% global error both before and after splitting. The largest measured displacement from compression in this subset is below 0.048%. Increasing bond dimension alone cannot remove the obstruction to a single proper-support unitary. The conclusion relies on the polar lower bound computed from the roots. A large CMI loss by itself does not give this lower bound.

The obstruction is transient. For the first channels of layers 6 and 20 across both sizes and all preparations, the symmetric buffers of two sites per side have loss at most $1.34\times10^{-5}$ nats and optimal error below 0.00169%. Even the largest post-split error over all **trial** widths at these events is below 0.060% on the exact incoming roots. A run that missed earlier still fails the through-depth criterion.

## Effect of placing the extra site

For B with $J=0.5$ and $\eta=0$ the first-map comparison already shows a difference between the placements. All errors below are percentages. The two integers in parentheses count buffer sites before and after the ordered bond. A fit computed on the context can underestimate its global error.

| $N$ | Width and buffers | Optimum | Context fit | Global before split | Global after split | Compression displacement |
|---:|---|---:|---:|---:|---:|---:|
| 8 | 4 (1,1) | 0.025742 | 0.019955 | 0.070411 | 0.075645 | 0.040788 |
| 8 | 5 (2,1) | 0.000931 | 0.000881 | 0.021429 | 0.034767 | 0.035893 |
| 8 | 5 (1,2) | 0.021599 | 0.019347 | 0.052772 | 0.058125 | 0.038228 |
| 10 | 4 (1,1) | 0.026906 | 0.020351 | 0.083481 | 0.086500 | 0.042360 |
| 10 | 5 (2,1) | 0.001038 | 0.000908 | 0.042546 | 0.053138 | 0.039991 |
| 10 | 5 (1,2) | 0.025924 | 0.020117 | 0.074375 | 0.077637 | 0.041443 |

## Where the narrow lift misses

Four additional B events at $J=0.5, \eta=0$ cover the first width-four miss on the untruncated eight-site trajectory, the first measured width-four miss at ten sites, and both endpoints. Each row compares the same channel and active width four. The CMI columns give losses in nats. The optimum and the remaining errors are percentages. The connected numbers use the actual recorded incoming MPO and the gate fitted to it. They come from the first timed repeats at [eight](data/scores/B8-10-L-1.json.gz) and [ten](data/scores/B10-10-L-1.json.gz) sites.

| $N$ | Map | Layer | $L_6$ | $L_4$ | Optimum | Exact input before | Exact input after | Connected before | Connected after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 60 | 15 | 4.86e-6 | 2.50e-4 | 0.02751 | 0.05625 | 0.06547 | 0.72662 | 0.72567 |
| 8 | 80 | 20 | 4.83e-6 | 2.43e-4 | 0.02684 | 0.05695 | 0.06798 | 0.93397 | 0.93479 |
| 10 | 92 | 19 | 5.40e-6 | 2.45e-4 | 0.02789 | 0.06802 | 0.07589 | 1.00230 | 1.00166 |
| 10 | 100 | 20 | 5.28e-6 | 2.46e-4 | 0.02760 | 0.07289 | 0.08233 | 1.12024 | 1.12029 |

On map 92 at ten spins the loss is small on the prescribed six-site diagnostic and intermediate on the four-site gate itself. Even a four-site unitary can attain 0.02789% in isolation. Its finite-context approximation from an exact input also stays well under 1%. On the connected trajectory the proposed update already exceeds 1% before splitting, and splitting slightly improves its distance to the target. The observed miss reflects accumulated error, including its effect on subsequent predictions. On this map moving the surplus site to the left reduces the five-site loss from $2.42\times10^{-4}$ to $8.15\times10^{-6}$ and the optimal error from 0.02713% to 0.00148%.

## Reproducing the untruncated eight-site pilot

The [pilot replay](data/pilot.csv) runs the interacting unbiased B circuit with a dense contraction of $YY^\dagger$ from each trajectory's **own** incoming root. It uses the same regularized thin polar fit. Three independent paths separate initialization from repeated SVD updates.

- `exact` starts from the double-precision prepared root. The gates act directly on the dense doubled window. The path never undergoes a split.
- `prepared` starts from the common MPO converted once to a dense matrix and then uses the same untruncated updates. Its initial distance to the prepared root is $7.42\times10^{-6}$.
- `split_pre` and `split_post` grade the third path, which starts from the same MPO, uses dense marginals again and performs the production SVD and routing procedure on each gate. It retains the split result as its next input. The post-split global errors agree with the timed spatial algorithm to within $5.53\times10^{-8}$ in absolute norm over all 240 points. The observer is used exclusively for scoring.

Each table entry gives the maximum global error in percent through the indicated horizon. A diagnostic continuation of the first path to 40 matchings checks the convention of counting 20 odd-even cycles. Only 20 matchings belong to the main study.

| Window | Exact start, uncut 20 | MPO start, uncut 20 | MPO start, split 20 | Exact start, uncut 40 |
|---|---:|---:|---:|---:|
| 4 (1,1) | 1.87760 | 1.87805 | 0.93479 | 3.09767 |
| 5 (2,1) | 0.36428 | 0.36416 | 0.18284 | 1.86470 |
| 5 (1,2) | 0.95727 | 0.95726 | 0.77267 | 2.97111 |

The original 1.88% and 0.36% estimates recur at 20 matchings. The untruncated four-site path first crosses 1% at map 60 with either initial state. Repeated SVD compression changes this conclusion at eight sites. The instantaneous distance improves in only 39 of the 80 four-site splits. On map 80 the split moves the proposed root by 0.04305%, yet the two trajectories started from the same MPO with and without splits end 1.70886% apart (`path_gap`). Thus the effect involves the preceding trajectory and its later gate fits. There is no basis here for assuming that looser truncation generally improves accuracy.

## Reproduction

With the dense reference checkpoints and common inputs prepared, run `python3 -Bm transition_tdvp.complete_layers.optima`. The `pilot` argument regenerates only the dense comparison. The `check` argument validates the stored data without any scratch files. Checks cover 52 channels, 1,674 placements, 132 fitted exact-input gates and 480 pilot records, with an additional comparison to the recorded spatial scores when present.

## Twelve-site first-channel check

The supplemental [omitted-site scan](data/omitted.csv) tests every allowed eleven-site gate on the first channel of all eight twelve-site inputs. There are eleven possible omitted sites for A and ten for B. Each gate must contain the channel support. This test uses only maps 0 and 1 of the reference trajectory. It makes no claim about later twelve-site maps.

For one omitted site, $X$ and $Z$ have four columns, one for each physical and reference bit pair at that site. Stream the rows of each matrix to accumulate $G=X^\dagger X$ and $H=Z^\dagger Z$. Write $G=A^\dagger A$ and $H=B^\dagger B$ with four-row factors from eigendecompositions. Matrices with equal column Grams are related by an isometry on their spans. The same minimum error therefore follows from the small polar problem $\min_U\|UA-B\|_F$. Evaluating the residual avoids subtraction of near-equal norms. The CSV includes the real upper triangles of both Grams in columns prefixed by `x` and `z`.

| Bath | $J$ | $\eta$ | Minimum error | Maximum error |
|---|---:|---:|---:|---:|
| A | 0 | 0 | <0.00005% | <0.00005% |
| B | 0 | 0 | <0.00005% | <0.00005% |
| A | 0 | 0.9 | 27.01689% | 27.01689% |
| B | 0 | 0.9 | 27.01689% | 27.01689% |
| A | 0.5 | 0 | <0.00005% | 0.14169% |
| B | 0.5 | 0 | <0.00005% | 0.33650% |
| A | 0.5 | 0.9 | 28.12048% | 28.15580% |
| B | 0.5 | 0.9 | 29.51345% | 29.52707% |

For any unitary, perturbing the incoming and target roots changes its residual by at most the sum of the two perturbation norms. The same inequality holds after minimization. The `radius` column sums the observer's empirical root allowances, at most $4.28\times 10^{-7}$ in absolute norm. The `lower` and `upper` columns use this allowance. Near-zero results are sensitive to small eigenvalues of the Grams. All biased cases still have first-channel minima above 27% after subtracting the allowance. This extends the observed obstruction at eight and ten sites to twelve sites.

To verify the archived scan without scratch files, run `python3 -Bm transition_tdvp.complete_layers.omitted check`. It checks coverage, reference allowances, Gram normalization and positivity, recomputes each optimum, and compares the reduction with a full polar fit on complex test matrices. To regenerate, prepare the dense checkpoints for maps 0 and 1 at 8, 10 and 12 sites under `LAYERS_WORK` and run `python3 -Bm transition_tdvp.complete_layers.omitted` with the study's one-thread settings. The command first checks all 52 and 68 smaller-size omissions against the independent QR results in [optima.csv](data/optima.csv). The maximum differences were $6.75\times10^{-9}$ and $1.18\times10^{-8}$ or less. Peak resident memory was 266 MiB on this run.
