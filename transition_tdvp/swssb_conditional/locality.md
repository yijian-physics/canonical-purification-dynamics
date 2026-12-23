# Exact locality, CMI and global-root controls

At a single SWSSB clock, the CMI destroyed by that clock tracked the signed error of the buffer-controlled gate across all six rates and both preparations. Across 2,645 nontrivial clock updates with proper windows, their Spearman correlation was 0.994. The parity-conditioned CMI gave 0.952 and the ordinary one-site CMI gave 0.025. Over a complete trajectory, small errors in many successive gates accumulated even without spatial truncation. On an eight-site absorbing ring at α = 0.05, a one-site buffer on either side gave a peak signed error of 0.0420 through time 8. Refining the physical step by a factor of four gave 0.0420 again. [Analysis data](results/locality_predictors.json) · [Full-rank trajectories](results/locality_oracle_n8_t8_dt0.25.csv.gz) · [Refined mesh](results/locality_oracle_n8_t8_dt0.0625.csv.gz)

## Experiment

The finite periodic chain has one classical Poisson clock per site. Its local column-stochastic channel is $K_h=\exp[h((1-\alpha)(A\otimes I)+\alpha S-I)]$ in the physical $X$ basis. The source distributions are uniform over odd words, or a product of fair, independent two-site distributions on $00,11$ with dimers $(0,1),(2,3),\ldots$. The dimer source has even total parity. We propagated the continuous-time probabilities only in the independent exact reference, lumping by one-site translations for the uniform input and two-site translations for the dimers. A regression compares both lumped solutions against the full finite generator. Both inequivalent dimer clock positions enter the diagnostics. [SWSSB model](https://arxiv.org/abs/2605.29113) · [Exact observer and gates](locality.py)

The exact source times are $0,0.125,0.5,2,8,32,64$. The six rates are $0.05,0.15,0.30,0.44,0.80,1.0$ and the ring sizes are $8,10,14,16,18$. The local exposure is $h=0.125$, with separate $N=10$ controls at $h=0.03125,0.25$. Each diagnostic applies a single clock to its exact input. The three-site support is $S$, the $r$ adjacent sites on either side form $B$, and the remaining sites form $E$. With fixed total parity, a one-site exterior is determined by $b$ and the support parity $q$. We include these limiting cases for validation and mark them separately in the analysis. [Eight sites](results/locality_n8.csv.gz) · [Ten sites](results/locality_n10.csv.gz) · [Fourteen sites](results/locality_n14.csv.gz) · [Sixteen sites](results/locality_n16.csv.gz) · [Eighteen sites](results/locality_n18.csv.gz) · [Exposure controls](results/locality_exposure_n10.csv.gz)

## Information and support

The full-exterior CMI for the channel support decomposes exactly on either fixed global parity sector,

$$
I(S:E\mid B)=H(Q_S\mid B)+I(S:E\mid B,Q_S).
$$

Here $Q_S$ is a deterministic function of $S$ and, separately, of $(B,E)$. The first term remains unchanged by a parity-preserving local clock, since the joint marginal on $(B,E,Q_S)$ is conserved. Thus the channel-induced loss $\Delta I$ is identical for the ordinary and parity-conditioned support CMIs. For the coupled stochastic channel $S\to S'$, it also equals $I(S:E\mid S',B,Q_S)$, showing directly which information about the incoming configuration the channel discards. For a collar $C\subset E$ the analogous loss requires just the physical marginal on $S\cup B\cup C$. Data processing gives $0\le\Delta I_C\le\Delta I_E$.

For a quantitative connection, define $\tilde p(s,b,q,e)=p(s\mid b,q)p(b,q,e)$. The controlled rotation maps $\sqrt{\tilde p}$ exactly to $\sqrt{K_h\tilde p}$. The root distance between $p$ and $\tilde p$ is bounded by $\sqrt{I(S:E\mid B,Q_S)}$, from the Hellinger–relative-entropy inequality in nats. The triangle inequality therefore bounds the exact one-gate signed error by the sum of the pre- and post-channel square roots of that CMI. The measured loss also reflects how strongly the specific local channel acts. For example, at α = 1 individual clocks fix the uniform odd state, whose ordinary full-exterior CMI is $\log 2$. At $N=18$, $t=64$ the dimer input at the same rate has parity-conditioned CMI 0.00258 at $r=0$ while the channel loss is at roundoff.

![CMI and one-gate signed error against symmetric buffer size on the eighteen-site ring](locality.png)

The dashed α = 1 curve is omitted from log plots when all its values are at roundoff. The table gives finite-ring decays at $N=18$, $t=8$, with the clock centered at site 1. The length shown is the secant $4/\log[I_Q(0)/I_Q(4)]$ in lattice sites. It describes the measured interval between radii zero and four. Inferring a thermodynamic Markov length would require a separate size and distance limit.

| α | Uniform odd $I_Q(0)$ | Uniform odd $I_Q(4)$ | Length, odd | Length, dimers |
|---:|---:|---:|---:|---:|
| .05 | .00415 | .000116 | 1.12 | 0.80 |
| .15 | .00884 | .000112 | 0.92 | 0.91 |
| .30 | .0190 | .000285 | 0.95 | 1.05 |
| .44 | .0275 | .000471 | 0.98 | 1.10 |
| .80 | .0163 | .000374 | 1.06 | 1.40 |
| 1.0 | roundoff | roundoff | undefined | 4.98 |

On the uniform odd ring at $t=8$, the $r=4$ single-gate errors were 0.000350, 0.000408, 0.000623, 0.000788, 0.000711 and roundoff in increasing rate order. The active rate .80 required more accuracy work than .05 here, while the near-transition case .44 had the largest error. The stationary α = 1 endpoint provides an exact active-phase counterexample to a phase-based support rule.

## Which metric predicts the required radius?

The 3,528 measurements at fixed exposure give 630 distinct radius profiles. For each profile we took the smallest radius attaining the specified **one-clock** signed error. On five rates, we selected the scalar metric threshold minimizing mean absolute radius error, then predicted the sixth rate and rotated the holdout. We used a fixed grid of candidate thresholds, adopted the smallest minimizing threshold, and fell back to the parity-complete radius if every smaller radius exceeded it. Correlations below omit the one-exterior-bit limit and events moving the global root by at most $10^{-8}$. CMI values below $10^{-12}$ and errors below $10^{-8}$ are treated as ties for this correlation.

| Predictor | Spearman, conditional error | Spearman, optimal supported error | Radius MAE for conditional error .01 | Radius MAE for .001 |
|---|---:|---:|---:|---:|
| Ordinary single-site, full exterior | .025 | .065 | .535 | 1.887 |
| Ordinary three-site support, full exterior | .130 | .200 | .398 | 2.237 |
| Ordinary support, one-site collar on both sides | .565 | .493 | .400 | 1.013 |
| Parity-conditioned support, full exterior | .952 | .939 | .273 | .356 |
| Channel loss, one added site per side | .992 | .970 | .141 | .084 |
| Channel loss, two added sites per side | .994 | .973 | .105 | .078 |
| Channel-induced CMI loss, full exterior | .994 | .975 | .090 | .056 |

A one-site collar on each side gives radius MAE .084 at .001 and uses only the local marginal on the gate plus two sites. This makes the loss accessible during amplitude evolution. A smaller collar can hide exterior correlations because its loss lower-bounds the full loss. Independent sampling follows this finite-collar quantity through 256 sites. [Size study and uncertainty](collar_scaling.md) At the .001 one-gate target, the full loss selected the exact controlled radius 94.6% of the time. It undersized 3.8% of cases. For the more expressive, globally optimal supported gate the loss gave radius MAE .348 at that target. Pooling three different clock exposures on ten sites, the MAEs for the conditional gate at .001 were .526 for parity-conditioned CMI, .206 for loss and .045 for the empirical score $h\Delta I$. These scores are observed correlations and calibration results. Each comparison reflects this finite family of source states, gates and geometries. [Fold thresholds and errors](results/locality_predictors.json) · [Analysis code](locality_analysis.py)

The separate full-trajectory test uses the maximum score over source orientations and exact probe times through time 8 to predict the radius that meets the signed error against the split root. On the 24 size–rate–preparation combinations at $N=8,10$, the loss classifier recovered the radius in every held-out case at .01 and .001. Every evolving case in this particular grid needed the largest symmetric radius. The stationary uniform odd input at α = 1 needed none. This simple division limits the predictive information in the trajectory classification.

## Intrinsic recovery, fitting and canonical gauge

Let $X_{w,e}=\sqrt{p(w,e)}$ and $Y_{w,e}=\sqrt{p'(w,e)}$, where $w=(s,b)$. The best orthogonal on the active window minimizes $\|OX-Y\|_F$. Its achievable squared distance is $\|X\|_F^2+\|Y\|_F^2-2\|YX^T\|_*$, and its real optimizer also attains the complex-unitary optimum. We evaluate the residual directly after the SVD to avoid subtracting nearly equal norms. In the trajectories we fit this oracle on the exact pre/post split roots, then apply it to the evolving signed amplitude. We resolve null-space freedom toward identity within window-parity blocks. A second oracle independently optimizes each $(b,q)$ block, isolating the extra restriction of leaving every buffer bit fixed. The original marginal-root Procrustes uses the same active sites and an additional fitting site on each side wherever available. Both exact oracles use exponential small-system data.

| Uniform odd, $N=16$, $t=8$, $r=2$ | Original Procrustes | Conditional | Optimal with frozen $b,q$ | Optimal on $S+B$ |
|---|---:|---:|---:|---:|
| α = .05 | .002942 | .000976 | .000823 | .000263 |
| α = .15 | .004826 | .001314 | .001169 | .000469 |
| α = .44 | .006719 | .002161 | .001988 | .000582 |
| α = .80 | .009585 | .001816 | .001743 | .000404 |

For α = .15, training the best possible frozen-buffer rotation on global information reduced the error by 11%. Allowing the buffer symbols to rotate as well yielded a further 60% reduction. The remaining .000469 is an intrinsic finite-support residual for this event. The control separates three effects at the same size, state and clock.

For accumulation we used no spatial truncation. At each finite-time Strang clock we evolved an independent physical population for the oracle, tracked a signed amplitude for each lift, and compared against both the split root and the continuous-time root. The journal includes the largest and summed one-gate residuals, continuous splitting error, $\|A-\sqrt{p_{\rm split}}\|$, $\||A|-\sqrt{p_{\rm split}}\|$ and $2\|\min(A,0)\|$. The last two quantities distinguish population-magnitude error from changes of canonical sign. Their norms are diagnostics, and can overlap.

| Uniform odd, $N=10$, $r=2$, peak signed error through $T=8$ | Original, exact marginal | Conditional, exact marginal | Conditional, amplitude only | Optimal, global roots |
|---|---:|---:|---:|---:|
| α = .05 | .13173 | .07717 | .02381 | .01034 |
| α = .15 | .28292 | .11618 | .04254 | .03271 |
| α = .44 | .60488 | .25937 | .11194 | .06700 |
| α = .80 | .80277 | .27091 | .12333 | .07458 |
| α = 1 | roundoff | roundoff | roundoff | roundoff |

The globally trained greedy optimum is a true one-clock floor. Its accumulated trajectory depends on how successive residuals combine. At $N=8$, α = .05, $r=1$, the self-fed lift peaked at .04205 and the greedy global oracle at .08613. With a seven-site gate at $N=8$, global parity fixes the single exterior bit. At α = .15 the peak errors in all four methods were then the physical splitting errors, .003271 for a maximal step .25 and .000206 for .0625 on the uniform odd state. The dimer control gave .003996 and .000355. [N10 trajectories](results/locality_oracle_n10_t8_dt0.25.csv.gz) · [Fine-step controls](results/locality_oracle_n8_t8_dt0.0625.csv.gz)

Over longer relaxation at $N=8$, α = .05, $r=1$, the uniform-odd feedback error against the split root increased from .04189 at time 8 to 1.44579 at time 32. The corresponding canonical-sign distances were .00442 and 1.49273, while the magnitude errors were .04099 and 1.16705. At active α = .80 the same signed errors were .21825 and .40994, with canonical-sign distances zero and .04032. In the absorbing control, short instantaneous conditional correlations coexisted with large long-time amplitude drift. [Through time 32, both preparations and all six rates](results/locality_oracle_n8_t32_dt0.25.csv.gz)

## Reproduction

Run from the repository root. The exact experiments need NumPy and SciPy. The figure also uses Matplotlib.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pkg=transition_tdvp.swssb_conditional
python3 -m "$pkg.locality" 8 10 14 16 18
python3 -m "$pkg.locality" 10 --exposures .03125 .25
python3 -m "$pkg.locality_oracle" 8
python3 -m "$pkg.locality_oracle" 10
python3 -m "$pkg.locality_oracle" 8 --dt .0625
python3 -m "$pkg.locality_oracle" 8 --horizon 32
python3 -m "$pkg.locality_analysis"
python3 -m pytest -q transition_tdvp/swssb_conditional/locality_test.py
```
