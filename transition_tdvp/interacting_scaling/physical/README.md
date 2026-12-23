# Study A physical loss observer

[Direct trajectories](direct.csv) · [Finite exposures](probes.csv) · [Whole-chain bounds](bounds.csv) · [Screened samples](samples.csv) · [Bare samples](bare.csv) · [Work records](jobs.csv) · [Replay](#replay)

**At $V=.5$, the screened 17-site path through $T=2$ satisfies the fixed six-site loss criterion.** The maximum loss is between $4.786\times10^{-6}$ and $9.616\times10^{-5}$ nats. This is a property of the physical schedule. It does not certify the global signed amplitude produced by either solver. At $V=1.4$ the six-site classification remains unresolved beyond nine sites. The original unscreened histories already leave the low-loss regime at seven sites.

![Loss and polar optima](loss.png)

## Selection and direct measurements

The [plan](../PLAN.md) fixes the original spin schedule and the [alternate protocol](../screen.json). Here and in the raw records a window of width $w$ starts at the left endpoint of the channel minus $\lfloor(w-d)/2\rfloor$ for a $d$-site channel, then clamps to the open chain. Width six is primary for $N\ge7$. Five-site results use width four only. The common reference is the actual ordered Strang circuit at ceiling .025 with mandatory clocks .001, .01, .2, .25, .5, 1, 1.2, 2. The direct five- and seven-site nonblind runs extend to 3. No reconstruction bath enters any trajectory here.

The [earlier controls](../../predictor_drift_lift/REPORT.md) use ceiling .0025 to .25. A fresh propagation of all 606 mixtures reproduced the four-site diagnostics.

| $V$ | Max $L_4$ | Sum $L_4$ | Sum $\sqrt{L_4}$ | Max $L_6$ | $L_6$ at extra exposure, .25 |
|---:|---:|---:|---:|---:|---:|
| .45 | .0000353783 | .00223331 | .72330 | .00000142881 | .00013735 |
| 1.4 | .0000763947 | .00512923 | 1.24808 | .0000109902 | .00104911 |

The extra exposure applies a central XX mixture on a separate copy at each mandatory clock. Its zero-based left site is $\lfloor N/2\rfloor-1$, and the semigroup exposure is $1/8$, giving flip probability $(1-e^{-1/4})/2=.11059960846$. Both earlier controls exceed the six-site cutoff under this common exposure. Actual substep losses alone would obscure this distinction.

The common .025 mesh gave the following maxima in nats through $T=2$. The last column takes the maximum over finite-exposure copies on the screened trajectory. These copies are excluded from the running path sums.

| $N$ | $V$ | Original $L_6$ | Screened $L_6$ | Screened finite $L_6$ |
|---:|---:|---:|---:|---:|
| 7 | 0 | <1e−12 | 1.885e−7 | 1.190e−7 |
| 7 | .5 | .00034154 | 4.174e−6 | 1.048e−5 |
| 7 | 1.4 | .00072447 | 2.939e−5 | 7.663e−5 |
| 9 | 0 | .00095982 | 2.005e−7 | 2.066e−7 |
| 9 | .5 | .00185280 | 4.809e−6 | 1.457e−5 |
| 9 | 1.4 | .00326883 | 3.957e−5 | .00011111 |

The fixed original protocol misses at .475 and .275 for seven sites at $V=.5,1.4$. The screened alternative starts from the same vacuum and applies independent single-spin X mixtures of probability .30. Every physical spin step ends with a full X sweep and then a Z sweep, both ordered left to right with probability $(1-e^{-2h})/2$. All three types of dissipative operation contribute to the trajectory score. At nine sites and $V=1.4$ the four-site screened peak .00010805 still exceeds threshold. The eight-site peak is $8.14\times10^{-7}$. The .00011111 finite six-site loss also exceeds threshold, while the eight-site finite maximum is $8.16\times10^{-7}$.

At the seven-site $V=.83$ transfer, the screened six-site peak is $1.114\times10^{-5}$ and the finite maximum is $2.825\times10^{-5}$. This measurement was run after the policy freeze. Conjugating the complete circuit by the local Z rotations changes neither reduced entropies nor the polar optimum. The independent density observer therefore works in the unrotated coordinates. The [test](physical_test.py) verifies the covariance of all physical maps on an explicit rotated layer.

**Motion and interaction.** At nine sites the largest sampled signed-root distances from the matched screened $V=0$ state are 1.312% and 3.544% at $V=.5,1.4$. The corresponding seven-site differences reach 1.067% and 2.900%. The endpoint nine-site distance from vacuum is about 1.383. By time 2, the nine-site state is very close to maximally mixed, with purity about $1/512$ and the two interaction differences down to .00663% and .02753%. Thus the late screened trajectory is substantially easier than the original model. The original nine-site differences from the unscreened control reach 49.3% and 95.6%. Sustained small loss in the screened variant cannot establish long-time performance in the original model.

## Direct observer

For any local trace-preserving channel, the $BE$ and $B$ marginals are unchanged. The difference in conditional mutual information equals

$$
 L_w = G_N-G_w,\qquad G_R=S(\Phi(\rho_R))-S(\rho_R).
$$

[Direct propagation](direct.py) updates the physical density and evaluates these entropy gains with natural logarithms. Conjugations preserve full entropy. Every evolved state commutes with total Z parity, including after a single X mixture. The two diagonal blocks contain the entire density. The code retains **both** blocks and uses no parity record. Small negative values due to floating-point cancellation are retained in the logs and clipped to zero before taking square roots or summing in the CSV. The tests compare the identity with all four unblocked CMI entropies.

[Finite diagnostics](measure.py) diagonalize both physical roots and unfold each into $4^w$ paired rows against the **entire** exterior. A joint QR and polar factor give $\min_U\|U X-Z\|_F$ on that one window. At $N=9,V=1.4$ the worst original finite errors at widths 4, 6 and 8 are 6.573%, 3.342% and .505%. The screened values are .252%, .0782% and .00118%. These are exact-input single-gate diagnostics. They do not bound an arbitrary multigate controller or certify a trajectory.

## Bounding the missing exterior on larger chains

The [spatial observer](pauli.py) propagates the physical density in unnormalized Pauli expectation coordinates. A full Pauli vector has norm $2^{N/2}\|\rho\|_F$. Its initial screened train is the product of $(1,0,0,.4)$ and every preparatory X loss is zero. This accounts for the $N$ initial channels analytically. The remaining 82 steps include 3,116 dissipative updates at 13 sites and 4,100 at 17.

Each local unitary is orthogonal in this chart. A mixture of unitary conjugations is contractive. With the orthogonality center in the block, an SVD tail gives the full lost vector norm. The observer adds those norms after each split. The paired X and Z refreshes contract every nonidentity Pauli word by at least the factor $e^{-2h}$ in the sense that its remaining magnitude is at most this fraction. Their one-site operations need no split truncation. Apply this factor to the accumulated traceless error after the complete refresh. No identity coefficient can mix into the others. Selection of a local Pauli marginal is an orthogonal coordinate restriction. Resetting the identity coefficient to its exact value and projecting onto Hermitian parity blocks cannot increase the error.

If the propagated radius plus a numerical allowance is $e$, the local Frobenius error on $d=2^w$ physical dimensions is at most $e/\sqrt d$. The [bound calculation](bound.py) evaluates the entropy gain for the approximate full-rank local density $a$. For these random-unitary channels $G(a)=\sum_i p_i D(U_i a U_i^\dagger\Vert\Phi(a))$ is convex by joint convexity. A supporting tangent lower bound is

$$
 G(\rho)\ge G(a)-\frac{e}{\sqrt d}\left\|\left[\log a-\Phi^\dagger(\log\Phi(a))\right]_{\rm traceless}\right\|_F .
$$

For an upper bound add the same uncertainty to $G(a)$ and a remainder $e^2/[d(\lambda_{\min}(a)-e/\sqrt d)]$ if the denominator is positive. This follows by bounding the derivative of the matrix logarithm along the segment. The output entropy is concave. A remainder of one nat always suffices here because binary mixture gains are at most $\log 2$. Local lower and upper gains are denoted $a_{iw},b_{iw}$ for factor $i$.

**Global accounting.** A window eight sites wide can still omit correlations. Monotonicity of relative entropy implies $G_N\ge G_8\ge G_w$ on nested windows. The remaining entropy capacity after preparation is $C=N(\log 2+.3\log .3+.7\log .7)$. Unitary factors conserve entropy and the full gains telescope, so $\sum_i G_{iN}\le C$. Set

$$
 R=C-\sum_i a_{i8},\quad
 d_i=(a_{i8}-a_{iw})_+,\quad
 \ell_i=(a_{i8}-b_{iw})_+.
$$

Then $\ell_i\le L_{iw}\le d_i+r_i$ with nonnegative $r_i=G_{iN}-a_{i8}$ and $\sum_i r_i\le R$. Consequently the maximum is bounded by $R+\max_i d_i$, the sum by $C-\sum_i a_{iw}$ and the square-root sum by $\sum_i\sqrt{d_i}+\sqrt{mR}$ for $m$ post-preparation updates. This uses all dissipative updates in the prescribed order. The isolated finite-exposure copies cannot share this budget.

| $N$ | $V$ | Bond cap | Max $L_6$ interval | Sum $L_6$ interval | Sum $\sqrt{L_6}$ interval |
|---:|---:|---:|---:|---:|---:|
| 13 | .5 | 112 | [4.786e−6, 5.283e−5] | [.000617, .000666] | [.674, 1.066] |
| 17 | .5 | 112 | [4.785e−6, 9.616e−5] | [.000945, .001038] | [1.017, 1.635] |
| 13 | 1.4 | 80 | [3.881e−5, 5.842e−4] | [.003837, .004429] | [1.595, 2.985] |
| 17 | 1.4 | 80 | [3.879e−5, .001089] | [.005762, .006915] | [2.349, 4.575] |

These bounds hold in exact arithmetic with the measured truncation tails. The implementation adds $2\times10^{-9}$ to the Pauli error and $2\times10^{-12}$ per gain for numerical rounding. This is numerical validation, without directed interval rounding. On the nine-site .5 trajectory all 6,396 measured 4/6/8-site gain intervals contained the independent dense values. The largest ratio of absolute discrepancy to the larger radius was below .000883. All direct maximum, sum and square-root sum measurements also fall inside the corresponding whole-path bounds.

For $N=17,V=.5$ the residual capacity bound is $9.1373\times10^{-5}$ including $3.65\times10^{-7}$ from gain uncertainties. The wall time was 355.17 s and the peak process RSS was 133.8 MiB. At $V=1.4$ the four-site lower bounds already exceed $10^{-4}$ at both sizes. At width six the unallocated entropy dominates the interval, so tighter TT truncation alone cannot resolve the stronger case with this estimator.

## Sampled larger sizes

[Screened pilots](large.py) cover $N=13,17,25,33,65$ at all three couplings through time 2 with bond 20. They observe the central mixture each step and the finite-exposure copy at each clock. The gap $G_8-G_w$ gives only a lower bound before numerical uncertainty. [Sample summaries](samples.csv) subtract the two radii per call and distinguish both exposure schedules. These pilots cannot certify small loss. At 65 sites the maximum raw six-site finite gap is about $1.30\times10^{-5}$ and $8.97\times10^{-5}$ for .5 and 1.4. Uncertainties are too large to classify these raw values.

[Bare pilots](bare.py) use the same one-sided idea through .5 at most. Window estimates are projected onto the nearest density matrix in Frobenius norm. The trace distance bound is half the Pauli error. The finite-dimensional entropy continuity bound $T\log(d-1)+H_2(T)$ at distance $T$ controls each entropy, capped at $\log d$. [Bounds](bare.csv) distinguish actual steps and separate finite probes. The pilots stop at .5, tail .005 or 90 s tested after each step. A missing late observation is unresolved.

The bare CSV regrades the original [nominal records](bare_bounds/) with the floating-point allowance raised from $2\times10^{-9}$ to $2\times10^{-9}2^{N/2}$ in Pauli coordinates. This accounts conservatively for the pure input's large Pauli norm. At 13 sites the lower bounds on maximum $L_6$ for the actual central mixtures are .0003667 and .0004098 for $V=.5$ and $1.4$. At 17 sites they are .0003149 and .0002321. The corresponding finite probe lower bounds at 17 sites are .007366 and .002189. Thus even this single placement refutes sustained low loss for the original protocol. At 25 sites only the extra finite probes exceed the cutoff with these bounds. The interacting 33- and 65-site classifications remain unresolved. At 65 sites both interacting pilots stopped after the layer ending at .0575.

## Replay

From the repository root, with Python assertions enabled, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
D=transition_tdvp/interacting_scaling/physical
d=transition_tdvp.interacting_scaling.physical
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.audit" --blind
python3 -m "$d.bare"
python3 -m "$d.figures"
```

For fresh measurements use a disposable checkout and move both log directories to scratch first. Existing logs are resumable. The following commands repeat every scored measurement.

```sh
set -eu
scratch=$(mktemp -d)
mv "$D/raw" "$D/bare_bounds" "$scratch/"
python3 -Bu -m "$d.measure" control
python3 -Bu -m "$d.measure" 5 7 9
python3 -Bu -m "$d.measure" blind
python3 -Bu -m "$d.large" 20 65 33 25 17 13
python3 -Bu -m "$d.bound" 9 .5 48 1e-11 8
for n in 13 17
do
    python3 -Bu -m "$d.bound" "$n" .5 112 1e-11 8
    python3 -Bu -m "$d.bound" "$n" 1.4 80 1e-11 8
done
python3 -Bu -m "$d.bare" --run
python3 -m "$d.audit" --blind --write
python3 -m "$d.audit" --blind
python3 -m "$d.figures"
```

The compact [raw records](raw/) include actual cumulative tails and uncertainties. The [early controls and timing pilots](pilots/) include the first direct checks and the 17-site Pauli timing scans at caps 56 and 108. They are excluded from the headline measurements. [Work records](jobs.csv) include observer wall and process CPU times. RSS is the process high water mark and can include preceding runs in the same invocation.
