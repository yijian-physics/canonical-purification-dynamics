# Spatial crossing tests

The same [frozen policy](POLICY.md) acts on every chain. A starts at the all-zero product. Each B layer starts afresh on its own numerical A checkpoint. The bridge is a separate evolution on a doubled chain. All errors are **signed Frobenius distances in fractions**, without gauge adjustment or positivity repair. We require the distance plus the reference margin to be strictly below 0.01 at every scored point.

![Interacting signed-root errors and bond dimensions and paired zero-coupling timings](crossing_data/crossing.png)

Lines show continuous evolution A. Markers give the maximum across each B reconstruction, including its input. The dotted vertical line marks log 2. Bars show medians with observed ranges for A plus all twelve B reconstructions.

## From the product through 1.2

The raw maxima include inputs, openings, accepted substeps, bath prefixes and deterministic conjugations. Grid denotes the worst of the prescribed A and completed B endpoints. Final A and B are at 1.2. All six runs pass after adding the 0.000002 guard.

| N | V | A peak | B peak | Worst time | Grid | Final A | Final B | Max bond | A + B seconds | Total s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0 | .00001874 | .0001300 | 1.2 | .0001288 | .00001848 | .0001288 | 4 | .379 + .673 | 1.05 |
| 7 | 0 | .00002296 | .0001587 | 1.2 | .0001577 | .00002263 | .0001577 | 4 | .655 + 1.02 | 1.68 |
| 9 | 0 | .00002651 | .0001830 | 1.2 | .0001821 | .00002613 | .0001821 | 4 | 1.02 + 1.38 | 2.40 |
| 5 | .5 | .001158 | .0007616 | .05293 | .0007616 | .0001965 | .0001161 | 16 | 2.53 + .907 | 3.44 |
| 7 | .5 | .002533 | .002452 | .24914 | .002452 | .0004884 | .0001468 | 40 | 16.55 + 10.86 | 27.41 |
| 9 | .5 | .004155 | .003885 | .37473 | .003885 | .002255 | .001273 | 80 | 378.26 + 617.88 | 996.15 |

[Complete summaries](crossing_data/summary.csv) include measured setup, solve, contraction, retraction, opening, probe, observer and total times, work bonds, tangent dimensions, retries, ranks and local misses. Primary costs above are individual measurements. RSS high-water marks include Python and observations. At nine interacting sites the stored bond reached the cap at .24368. Peak work bond was 720, the tangent dimension reached 92,160 and RSS peaked at 401 MiB. Of 996.15 seconds, 905.08 went to solves. The run used 505 force or Newton evaluations with 393 coupled corrections, 15,293 Krylov iterations and four step retries. The independent observer took another 22.48 seconds.

All 131 misses of the inner solve target occurred during B. The worst relative solve residual reached .03804. Peak retraction loss was .0008543 and the largest negative-root norm was .0009870. The completed critical B endpoint had signed error .0004871. The solver's internal residual targets and the global error test measure different things.

The two A-only extensions through 8 pass. At five sites and V = .5 the peak and final errors were .001158 and .0008270. At seven sites and V = 0 they were .00002769 and .00001180.

### Independent scoring and time controls

[The observer](crossing_reference.py) exponentiates the physical density generator and evaluates its principal square root through nine sites. For each physical channel with flip $W_k$ the density is mixed with $W_k\rho W_k^\dagger$. The solver gets an exposure $u=-\log|2e^{-t}-1|/2$ and a deterministic flip after the stochastic part for $t>\log 2$. Accepted stochastic substeps use $(1-e^{-2u})/2$. Completed channels are scored at the prescribed $1-e^{-t}$, including **exact** half mixing at $t=\log 2$. No singular time-local generator crosses the pole. Only the V = 0 large-chain observer uses the exact dual representation.

* Holding the A state fixed at five and seven sites, [exposure 9 versus 11](crossing_data/halfmix.csv) changed the submitted roots by at most 1.156 × 10⁻⁸ over all prefixes. The separate joint refinement halves the initial and bridge openings from .001 to .0005 and sets exposure 11. Its largest interacting peaks at five and seven sites are .001134 and .002506.
* The signed state is checked before any inspection. For small chains the logs record the norm of the negative part of its Hermitian component, the skew norm and the normalization drift. On larger chains the reported skew uses a transfer overlap subject to cancellation near zero. Negative weight there is unavailable.
* The [per-run directories](crossing_data/) hold `steps.csv.gz` with accepted times, rank vectors and errors, `calls.csv.gz` with solver work including retries, and `layers.csv` with standalone and amortized clocks. Prefix clocks start at the solver call. Aggregate A charges the physical adapter too. B charges each copy, exposure and deterministic flip. Observers are timed separately. No solver reads these files.

## Physical bridge on 10 and 14 sites

A four-site loss window leaves both remote ends outside. At exposure 1/8 the CMI loss and optimal restricted-unitary error are .00071107 nats and .01393279 at $t=.001$, rising to **.34776713 nats and .33740104** at $t=\log 2$. These diagnostics are independent of the updates. The fitted lift uses the original one-site fitting halo. Its width-four restriction misses 1% even early. Both spatial S-II-P and the exponentially stored product control pass all these joins.

| Method | Early, exact input | Early, own input | Critical, exact input | Critical, own input | Critical own added ms at N = 7, V = .5 |
|---|---:|---:|---:|---:|---:|
| Spatial | .00001581 | .00001587 | .00001581 | .0001898 | 15.92 [15.02, 23.07] |
| Product blocks | .001032 | .001032 | .001032 | .001049 | 10.19 [10.15, 13.42] |
| Fitted lift | .01394 | .01394 | .3374 | .3374 | 6.98 [6.71, 8.16] |

Columns give worst raw bridge errors over sizes and couplings. Times are medians and ranges from three alternating trials. [All rows](crossing_data/bridges.csv) include preparation cost, each additional cost and preparation bounds. Exact inputs serve only as a diagnostic. Own-input errors compare the submitted joint root to an independently prepared physical target at every accepted exposure. The observer checks orthogonal support before constructing the two-term exact reference.

[The projected jump solver](../compact_siip/orbit.py) contracts the full spatial chain. For involutive product conjugations $U$ it tests overlap and mixed third moments before trying the frame $F=(Y,UYU^\dagger)$. Contract $G_{ij}=\mathrm{Tr}(F_iF_j)$ and $T_{ijk}=\mathrm{Tr}(F_iF_jF_k)$ by streaming MPO transfers, with cubic bond workspace for triples. Conjugating the *test* operator permutes the first index, giving $L_{ijk}=T_{1-i,j,k}-T_{ijk}$. Use damped Newton for the opening $T(z,z)=T(x,x)+hL(x,x)$ from $x=(1,0)$, then RK4 on $2T(z,\dot z)=L(z,z)$ with radial removal and Gram normalization. Form the signed MPO combination by a direct sum over the changed interval. This uses a numerical opening plus 48 force evaluations, with no analytic branch weights in the update. Halving the opening reduces the isolated peak from .00001581 to .000008300.

The two-copy preparation test uses $\|Y\otimes Y-X\otimes X\|_F$ against the exact half root $X$ at every A and selected B prefix. The guarded maximum, including two reference margins, was **.003587**. The primary timing charges twice the deterministic preparation and uses independent copies. A [second check](crossing_data/pair_check.csv) runs both preparations independently from scratch. All eight pairs had bitwise identical full-path hashes. The independent 14-site critical interacting check spent 12.02 and 11.88 seconds on the respective halves and reproduced the bridge trajectory.

## Cost at matched accuracy

Three alternating trials per method, double precision and one BLAS thread per process, on the same shared machine. Other processes competed for CPU during these tests. The current frozen standard is the relevant same-machine comparison.

| V = 0 | Peak, either | Frozen seconds | Adaptive seconds | Peak adaptive RSS, MiB |
|---:|---:|---:|---:|---:|
| 17 | .00025816 | 4.82 [4.37, 4.93] | 4.85 [4.61, 4.97] | 75.1 |
| 33 | .00036468 | 9.25 [8.96, 10.22] | 9.95 [9.80, 10.30] | 80.4 |
| 65 | .00051543 | 22.36 [16.76, 26.83] | 22.58 [20.29, 22.60] | 77.8 |

[Both paths](crossing_data/replays.csv) use bond four throughout after opening. The 65-site adaptive median was 1% above the frozen run. The earlier archived 13.69 seconds was faster than either median here. The replay spread exceeds the adaptive overhead.

[Matched ablations](crossing_data/profile.csv) compare passing runs at V = .5 with the same cap and controller. At five sites through 1.2, contraction tiling reduced median A time from 5.565 [5.507, 5.618] to 1.737 [1.714, 1.928] seconds at peak .001158. At seven sites through .2, it reduced 18.146 [17.793, 18.179] to 2.457 [2.238, 2.466] at peaks .002453 and .002452. Both used 46 forces at seven sites. Median solve time fell from 15.68 to 1.55 seconds, source assembly from 1.77 to .227.

For the five-site critical B layer, explicit RK4 required 160 forces and 1.422 [1.419, 1.465] seconds, peak .000929. The implicit endpoint rule required eight corrections and .0829 [.0786, .0884] seconds, peak .000245. Both start from the same computed A state. The initial non-default RK4 adapter consumed a generator twice. The [profile](crossing_profile.py) explicitly materializes its MPO cores once before the general coupled call. The correction does not affect the frozen default policy.

## Large interacting attempts

Only a short prefix is certified for V = .5. All three attempts used increasing per-cut ranks and the common cap 80. A workspace guard or time limit stopped them before a full run.

| N | Last certified t | Last accepted t | Raw distance to split observer | Reference radius | Stored / work bond | Peak MiB | Stop |
|---:|---:|---:|---:|---:|---:|---:|---|
| 17 | .004891 | .024737 | .003954 | .073591 | 25 / 486 | 440 | Source workspace after 71.24 s |
| 33 | .004276 | .010000 | .003625 | .027447 | 23 / 489 | 1004 | 120 s budget |
| 65 | .002470 | .002470 | .000866 | .004827 | 23 / 209 | 690 | 90 s budget |

The independent physical split observer groups the diagonal $Z,ZZ$ terms into $D$ and the $XX$ rotations and dissipators into $X$. A single symmetric step applies $D/2,X,D/2$ for time $t$. The first diagonal rotation leaves the input invariant. Distinct subsets of the physical path flips give orthogonal computational states from the vacuum, permitting a square-root MPO for the dissipative layer. Apply the remaining physical rotations with local SVD tolerance $2\times10^{-14}$.

CPTP maps contract trace norm on Hermitian inputs. The integrated Strang defect is bounded by $t^3(C(D,X)/24+C(X,D)/12)$, where $C(A,B)=4\sum_b \|b\|(\sum_{a:\,\mathrm{supp}(a)\cap\mathrm{supp}(b)\ne\emptyset}\|a\|)^2$ bounds the nested commutator $[A,[A,B]]$. Terms within either layer commute. Use $2|c|$ per Hamiltonian term and $2\gamma$ per jump. The Powers–Størmer inequality bounds the signed principal-root error by the square root of this trace-distance bound, with the numerical guard added. At 17 and 33 sites, later small raw differences are therefore inconclusive.

## Reproduce

From the repository root under the environment in [the main report](REPORT.md), run the following commands. The first command reruns all cases and writes fresh files.

```sh
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_grid all
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_pair
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_halfmix
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_profile 5
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_profile 7
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_audit
python3 -m transition_tdvp.adaptive_spatial_siip.crossing_plot
```
