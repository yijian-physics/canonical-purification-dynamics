# Test B · Fixed loss, changing spatial complexity

[Plan](PLAN.md) · [Exterior extension](EXTENSION.md) · [Nested sequences](summary.csv) · [Fresh paired timings](timing.csv) · [Polar span](span.csv) · [Raw data](data/) · [Audit](audit.py)

**A zero-loss channel can defeat a local fitting algorithm.** On seven spins at $V=0,\tau=.2,p=.5$ the fixed nearest-neighbor XX probe at sites (2,3) has incoming and outgoing CMI .7133142 nats, loss at roundoff, optimal width-four error below $3\times10^{-8}$ and root motion .163134. Adaptive V2 chooses 4/6 and produces **11.5355%** guarded signed error. One exterior Haar gate at (5,6) takes the error below **.000204%** on every held-out sequence, with precisely the same support, loss and attainable optimum. The gate crosses the fit boundary while remaining within the exterior.

An [independent replay](span.py) uses the physical sparse Liouvillian in place of the dimer formula. For $P$ the joint training-span projector, the identity extension forces $(I-P)(UX-Z)=(I-P)(X-Z)$. Before scrambling, the training residual is only $9.38\times10^{-12}$, yet the norm outside the span is $1/\sqrt 2$. The missed displacement is .11535293 and the in-span error is only $7.45\times10^{-12}$. A single Haar gate raises span dimension from 8 to 16 and reduces the outside norm below $10^{-12}$. The [raw trials](data/) separately score a fresh marginal fit on the exact input, the numerical gate on that input before truncation and the returned MPS. All three errors fall below $3.62\times10^{-8}$ here. An independent [spectator SWAP check](data/swap.csv) reverses the effect on a 5+5 bridge with one vacuum site at each end. At unchanged six-site loss $2.46908\times10^{-6}$ and optimum .006063%, moving the spectators next to the gate raises the 6/8 raw fitted error from .064085% to 2.28186%.

## Paired results

Changes of internal bond complexity can materially increase ranked solver cost at **fixed loss**. The table uses [30 supplementary fresh processes](data/timing/) with one ranked exposure each, alternating $D=0,16$ then $16,0$ for five seeds per case. Input and output digests and all signed errors match the main experiment. Entries are median isolated milliseconds with ranges, median within-seed ratios with full ranges, and median total milliseconds including preparation. All endpoints pass.

| Fixed partition | Loss (nats) | D = 0 | D = 16 | Paired ratio | Total 0 → 16 |
|---|---:|---:|---:|---:|---:|
| 11-site interior, preserve | ≈ 0 | 27.12 [26.90, 27.31] | 349.02 [338.49, 467.41] | 12.87 [12.58, 17.11] | 31.91 → 355.95 |
| 16-site bridge, change | .000002469 | 4.14 [4.12, 4.16] | 113.65 [112.73, 115.75] | 27.43 [27.23, 28.09] | 27.53 → 284.88 |
| 16-site bridge, change | .347767 | 4.11 [4.10, 4.17] | 114.34 [113.31, 118.12] | 27.69 [27.44, 28.78] | 27.88 → 285.95 |

The [11-site extension](extend.py) appends four vacua to the right of the seven-site zero-loss case. All circuit gates lie outside R. The physical fit marginal agrees within $2\times10^{-15}$ on the submitted MPO. V2 still misses at 11.5355%. The ranked midpoint solver uses the general sweep backend at both depths and scores below .000203% on both paired endpoints. Retained bond grows 4 → 64, working bond 24 → 128, projected dimension 916 → 5,632. Operator calls fall from 33 to 25 but median cost per call rises from .274 to 6.20 ms. Median process peak including preparation and observation rises from 71.6 to 238.5 MiB. The fitted window sees at most bond four internally while a distant cut reaches effective rank 63 (median). The performance variation is consistent with the solver traversing those exterior cuts.

Both bridges use the orbit backend at .001984% guarded error or less. Its projected dimension stays two but constructing the projected moments involves the entire input. The raw maximum bond rises from 16 to 64 in both cases. Their similar costs at very different losses offer a controlled comparison within this shortcut. The strong interior probe at $V=2,\tau=.5,p=.15$ instead uses a midpoint pivot solve. Its width-four optimum is 4.426%, loss .06231 and motion .15711. The peak effective rank stays 36 and costs vary little under the exterior two-site rotation. The data do not identify a residual causal effect of loss on general projected solves.

![Nested circuit results at fixed physical loss](paired.png)

Lines show medians and shadings show ranges across five independent sequences, except that the first panel shows maximum drift. Depth labels are equally spaced. The V2 bridge row at low six-site loss may choose smaller supports with different losses. Times in this plot come from the original sequence jobs under shared load. The separate paired processes above measure the two endpoints with less contention. A repeated depth or a repeated baseline gives no additional independent input.

![Internal root cut ranks, tail weights and entropy](cuts.png)

The second row shows the high-loss bridge. Effective ranks retain an absolute Frobenius tail of at most .001. Squared discarded tails are displayed above a floor of $10^{-11}$. Growth largely saturates by depth four. In the bridge preserve control the core bond remains 16 and scrambling three external vacuum sites on each side only changes a few limited ranks. The extension supplies a larger contrast.

## Coverage and checks

The [cases and independent observer](physics.py) use zero-based indexing. Seven-site probes use $S=(2,3)$, $W=[1,5)$ and $R=[0,6)$. The only nontrivial E gate acts at (5,6) and no preserve gate fits on this chain. At 16 sites the two five-site halves have three additional exterior vacua each, $S=(7,8)$, $W=[5,11)$ and $R=[4,12)$. The preserve arms scramble [0,3) and [13,16). The change arms scramble [0,5), [5,7), [9,11) and [11,16) independently. At depth 16 this gives 8, 32 and 80 gates respectively for the seven-site, bridge preserve and bridge change controls. The extension scrambles [6,11) with 32 gates. Every depth is a prefix of the same complex Haar sequence. The extension was selected after calibration and uses fresh seeds.

| Isolated row inventory | Ranked | V2 | Fixed 4/6 | Fixed 6/8 |
|---|---:|---:|---:|---:|
| Seven-site early, $V=4,\tau=.01,p=0$ | 30/30 | 30/30 | 30/30 | unavailable |
| Seven-site uncoupled | 30/30 | 25/30 | 25/30 | unavailable |
| Seven-site strong | 30/30 | 0/30 | 0/30 | unavailable |
| 11-site preserve | 30/30 | 0/30 | 0/30 | outside control |
| Low bridge, preserve | 30/30 | 0/30 | 0/30 | 30/30 |
| Low bridge, change | 30/30 | 25/30 | 25/30 | 30/30 |
| High bridge, both modes | 60/60 | 0/60 | 0/60 | 0/60 |

The 840 measurements cover 240 isolated inputs including nested points and repeated controls. The three seven-site cases have unchanged maximum effective rank across depths. The early case has strong coupling but short evolution. All local misses have confirmed error. All 240 ranked rows pass, including 120 midpoint and 120 orbit. This experiment gives no connected evolution credit. Fixed controls use V2 numerical kernels at fixed windows and cap 32. All proposals remain local. Prior to truncation the largest checked defect is below $2.5\times10^{-13}$. The 7,920 per-cut rows cover input, target and update. Blank fields reflect inapplicable diagnostics. RSS in the main measurements is cumulative per sequence including observers. Use fresh pairs for memory comparisons.

For interiors the observer diagonalizes the physical input and output densities. The 11-site extension represents its last five sites through the exact two-column isometry acting on the original end qubit. QR retains its triangular factor. The solver receives the expanded 11-site MPO. On a bridge, direct checks establish orthogonality of the two branches on each half, allowing the output spectrum and exact signed root to be assembled in two terms. Separate SVDs on each side compress the common exterior basis for the optimum. Ranks below $10^{-13}$ are omitted in this diagnostic only. Maximum drift is $2.06\times10^{-8}$ for the optimum, $6.72\times10^{-15}$ for root motion and $1.27\times10^{-14}$ for sorted density eigenvalues. Eigenvalues of the full Sylvester action are pair sums of root eigenvalues. Maximum density eigenvalue drift $\epsilon$ bounds their change by $2\sqrt{\epsilon}$ including null directions, below $2.26\times10^{-7}$. Every score includes the measured conversion error, $2\times10^{-6}$ per input and $2\times10^{-8}$ rotation allowance. These are numerical checks in double precision.

## Replay

From the repository root with the parent study environment, run the following commands. The audit checks distributed records, including identity hashes and depth pairs. The plots read those records. For new measurements choose an empty directory. Repeating the batch and timing commands resumes complete units.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
p=transition_tdvp.cmi_loss_complexity.scramble
python3 -m pytest -q -p no:cacheprovider transition_tdvp/cmi_loss_complexity/scramble
python3 -m "$p.audit"
python3 -m "$p.figures"
out="$(mktemp -d)"
python3 -Bu -m "$p.run" swap --out "$out"
python3 -Bu -m "$p.batch" --out "$out"
for s in 120215 120216 120217 120218 120219
do
    python3 -Bu -m "$p.extend" "$s" --out "$out"
done
python3 -Bu -m "$p.timing" --out "$out"
python3 -c 'from pathlib import Path; import sys; from transition_tdvp.cmi_loss_complexity.scramble.audit import audit; p=Path(sys.argv[1]); audit(p,p)' "$out"
```
