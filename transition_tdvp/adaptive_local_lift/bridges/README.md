# Two-copy XX bridge at fixed exposure

The initial adaptive results below use V1. The [second freeze](#second-freeze) repeats all isolated and independent adaptive joins and the two-clock input swaps.

[Isolated geometry](data/geometry.csv) · [All spatial joins](data/comparisons.csv) · [Preparations](data/prep/) · [Joined endpoints](data/joins/) · [Audit](audit.py)

**The gate and the fit need separate tests.** At .001 on two five-site interacting halves, an optimal four-site gate misses 1%. Six sites suffice for the optimum, but a six-site fit gives 2.282%. Reading one more physical site on each side brings the same active support to .0641%. At $\ln 2$ every tested proper support on these pairs has intrinsic error 33.74%. The restricted single-gate optimum puts no bound on the power of a deeper circuit with a larger causal cone.

## Reproducing the gap

The inputs are two copies of the physical B endpoint at $V=.5$. The bridge is the same physical XX channel across the central cut in every measurement, at exposure $1/8$. For the five-site halves at .001, all errors in this table are **before compression**. The fit is the original regularized polar rotation. The residual is its error on the marginal-root training matrix. Outside is the norm of the actual exact incoming purification outside the span of both training matrices. The unitary acts by identity there.

| Active / fit | Incoming CMI (nats) | Loss (nats) | Optimal % | Fitted % | Span dimension | Residual | Outside |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 / 6 | .016222 | .00071107 | 1.39328 | 1.39404 | 32 | .01385 | $3.16\times10^{-8}$ |
| 6 / 6 | .003005 | .000002469 | .006063 | 2.28186 | 2 | $6.65\times10^{-13}$ | .06776 |
| 6 / 8 | .003005 | .000002469 | .006063 | .064085 | 32 | $1.00\times10^{-5}$ | $1.39\times10^{-6}$ |
| 8 / 8 | .002806 | .000002154 | .005321 | 2.28244 | 2 | $6.65\times10^{-13}$ | .06777 |

With no halo each unfolded marginal root supplies a single column. The two extra sites resolve multiple exterior contexts, expanding the joint span and sharply reducing how much of the real input sees only the identity extension. This explains how a nearly zero training residual can coexist with a large gate error. Coverage alone is insufficient. At four sites the fit already covers the input well and the **optimal** gate still fails.

![Width and halo on an exact input and fixed six-site joins after adaptive preparation](halo.png)

The left panel compares exact inputs to the optimum for each active width. The right repeats the same fixed six-site update on independently prepared adaptive halves, changing only the fit width. These are diagnostic policy changes for the bridge. The frozen adaptive controller remains unchanged.

## Three physical comparisons

The [preparation driver](prepare.py) evolves A once from the physical vacuum in each independent process, then reconstructs each B layer from a separate copy of its own A. It checks split and unsplit endpoints for the lifts and every accepted S-II-P endpoint. The original lift on each half uses $4/\min(6,N-1)$, cap 32 and a .05 step ceiling. The adaptive arm uses the frozen parent policy. The [ranked solver](../../compact_siip/ranked.py) uses its default evolve and expose paths, including the reviewed half-mix convention. The lifts use the exact finite half-mix. Each physical endpoint is scored against the intended map.

The [join driver](join.py) stores three modes. Isolated joins receive the same MPO conversion of the principal roots. Shared comparisons use the same imperfect MPO snapshots under each of three producers, with matching input digests, at .001 and $\ln 2$. Own runs prepare the two halves independently from scratch for each method and actually apply the joined update. Preparation includes all A work through the requested clock and the one B layer, on both halves. The reported time uses the causal prefix of each A trajectory. The ranked observation timer includes observation of the full A history. Joining includes copies, recentering, gate fitting, application and spatial refactorization, or the full ranked exposure. Every returned state has a recorded digest. File replay of saved inputs is outside solver time. There is no communication between machines.

A join pays both $2\times10^{-6}$ reference guards. The overall upper score is the largest of the individual half scores, the synchronized pair scores at **every** preparation prefix and all guarded joined errors, including the input. No gauge alignment is made. Each probe is standalone and all failures remain visible. These single-run times on a shared host are feasibility measurements.

| 7 + 7, own | Time | Pair input % | Raw joined peak % | Total guarded % | Both prep s | Join s |
|---|---:|---:|---:|---:|---:|---:|
| Original 4 / 6 | .001 | .00536 | 1.39408 | 1.39448 | .133 | .222 |
| Adaptive | .001 | .15784 | 2.67415 | 2.67455 | .044 | .0126 |
| Ranked S-II-P | .001 | .000107 | .001585 | .001985 | .568 | .00544 |
| Original 4 / 6 | $\ln 2$ | 81.747 | 85.332 | 85.333 | 4.618 | .201 |
| Adaptive | $\ln 2$ | 65.564 | 71.675 | 71.676 | 2.782 | .00997 |
| Ranked S-II-P | $\ln 2$ | .018884 | .018950 | .357973 | 18.407 | .01866 |

Across 12 clocks per size, the ranked implementation passed 24/24 isolated and 24/24 independent joins, using its algebraically checked orbit on these inputs. Both default local methods passed 0/24 in each mode. The adaptive choice at .001 on seven-site halves used only two active sites after querying six. Its optimum alone on exact inputs was 1.6184%. Thus a cheaper fit here can worsen the support error.

On the shared seven-site ranked inputs at $\ln 2$, the original and adaptive gate errors were both approximately 33.74%, close to their exact-input values. Conversely, feeding the ranked join either lift's critical inputs exposed a separate cost. All four such critical swaps across both sizes stopped at the 180 s budget. Their preparation had already failed. At .001 all four swaps passed. Input quality and gate geometry must be tracked separately.

![Signed errors and measured solver time versus distance and CMI loss](crossing.png)

Solid curves include preparation and all guards. Dotted and dashed curves are isolated pre-compression diagnostics. The scatter panels use the common four-site CMI loss for every method. Hollow squares repeat the adaptive results at the loss of the selected support. These clocks do not establish a Markov length or an asymptotic crossover.

## Wider gate controls

A [fixed 6 / 8 bridge](wide.py) after two original local preparations passed at .001 on both sizes. The guarded total was .23225% on 5 + 5 and .06473% on 7 + 7. For a unit virtual bond inside the queried region we factor the incoming physical marginal into its two reduced parts and divide by their common normalization. The active gate itself is applied to the spatial state. No exact state or symmetry enters that optimization.

The [separate halo diagnostic](halo.py) keeps saved adaptive preparations, cap 32 and the active six sites fixed. At .01 on 7 + 7, the guarded score fell from 7.047% to **.654%** as the queried width grew from six to eight. Both preparations cost .115 s, with .291 and .504 s for the two respective joins. At 5 + 5 the corresponding errors were 7.043% and .630%. Both sizes also passed at .001 with the wider fit. At .2 the exact-input optimum on 7 + 7 at width six had already risen to 14.14%, with measured loss .12707 nats. The wider fit failed there. The extra information supports an early local solution only. This control changes the join independently of the solver preparing each half and contributes no frozen-policy pass.

## Independent geometry

[The observer](geometry.py) checks the exact support of the two output branches. For an incoming active unfolding $X$, the target is $Z=(cI+sD)X$ where $D$ is the doubled conjugation and $c^2,s^2$ are the two mixture probabilities. The output entropy therefore increases by their binary entropy. We evaluate the incoming and outgoing CMI in nats and compare $d_*=\sqrt{2-2\|ZX^\dagger\|_1}$ to $\sqrt{2-2e^{-L/2}}$ with numerical allowance $2\times10^{-7}$.

For large active blocks the **observer only** uses the verified even parity of each exact half. Separate its unfolding into row and column parity sectors. Opposite sectors pair under $D$. With $XX^\dagger=Q\Lambda Q^\dagger$, the nuclear norm can be computed by Cholesky factoring $Q^\dagger(I+2csD)Q$ in those pairs and taking the singular values of the upper factor times $\Lambda$. The action of a compact gate on the exact input also reduces to products of the two active marginals, so no full doubled density is formed. Dense complex tests check asymmetric supports, low rank, overlap, CMI loss and the sign-sensitive product error. The width-ten row for two five-site halves is a full-chain control only. The same width on 14 sites remains a proper but large window.

## Reproduction

Use the parent study's one-thread environment and repository root. The audit checks source identities, schedules, scores, input digests, strict locality and all 196 joins. A fresh campaign in a separate directory takes several minutes, especially for critical cross-input timeouts.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
d=transition_tdvp.adaptive_local_lift.bridges
python3 -m pytest -q -p no:cacheprovider transition_tdvp/adaptive_local_lift/bridges
python3 -m "$d.audit"
python3 -m "$d.figures"
work=$(mktemp -d)
out="$work/measurements"
cache="$work/states"
python3 -m "$d.geometry" --out "$out"
for n in 5 7
do
    for arm in legacy ranked adaptive
    do
        for copy in 0 1
        do
            python3 -m "$d.prepare" "$arm" "$n" "$copy" "$cache" --out "$out"
        done
    done
    for producer in exact legacy ranked adaptive
    do
        for arm in legacy ranked adaptive
        do
            python3 -m "$d.join" "$producer" "$arm" "$n" "$cache" --out "$out"
        done
    done
    python3 -m "$d.wide" "$n" "$cache" --out "$out"
    for r in 6 8
    do
        python3 -m "$d.halo" "$n" "$r" "$cache" --out "$out"
    done
done
python3 -c 'import sys,pathlib; from transition_tdvp.adaptive_local_lift.bridges.audit import audit; audit(pathlib.Path(sys.argv[1]))' "$out"
```

## Second freeze

[Refined policy](../refined.py) · [All 64 additional joins](data_v2/comparisons.csv) · [Independent half preparations](data_v2/prep/) · [Gate proposals](data_v2/joins/refined-refined-7/queries.json) · [Audit](revised_audit.py)

The [second freeze](../REVISION.md) uses a support impurity test to decide when to use the full 4 / 6 allowance. The [replay](revised.py) passes the new policy explicitly. Both sizes use the same exact inputs and earlier legacy and ranked snapshots by digest. Two new independent V2 preparations per size provide the refined inputs. The [query logs](data_v2/joins/) include rejected trials and charged fitting regions. This is a regression experiment on familiar inputs.

V2 still failed all 24 exact-input and 24 independent joins. At .001 the two-site support on 7 + 7 has impurity .00459. The controller queried six sites, accepted a two-site gate from five and missed at 2.675% guarded error. The four-site proposal gave a better physical-marginal check but a larger polar residual. Its intrinsic optimum of 1.393% would also have missed. At .01 the impurity rose to .0450 and the 4 / 6 fallback reduced the guarded score from 7.512% to 4.537%. Even the optimum there is 4.505%. For both sizes the input digests for the first two clocks matched V1 exactly, so the earlier fixed 6 / 8 fit diagnostic tested these same inputs. V1 and V2 timing data remain separate.

At $\ln 2$ on 7 + 7, the independent input error rose from 65.56% to 81.18%. The full guarded error worsened from 71.68% to **84.85%**. With the numerical ranked halves as common inputs, V2 remained near the 33.74% optimum. The preparation and the local support therefore contribute distinct problems. Reversing the swap, the ranked solver completed both early joins on V2 inputs but exhausted its budget for both critical joins. These individual measurements do not establish a speedup.

![First and second freeze bridge errors with their measured costs](revised.png)

The figure spaces the twelve observation clocks equally for readability. Run the last two commands below with the distributed data to verify and redraw the V2 panels. For fresh measurements, after the first replay above run the loop and the audit using its original `cache` and `out`.

```sh
v2="$work/revision"
for n in 5 7
do
    python3 -m "$d.revised" "$n" "$cache" --prior "$out" --out "$v2"
done
python3 -m "$d.revised_audit" --prior "$out" --out "$v2"
python3 -m "$d.revised_audit"
python3 -m "$d.revised_plot"
```
