# Failure of the frozen spatial solvers

[One-site and coupled timings](diagnostics/runs.csv) · [Scored trajectory points](diagnostics/endpoints.csv) · [Static bounds](diagnostics/capacity.csv) · [All spectra](diagnostics/cuts.csv.gz)

On five interacting spins, smaller time steps alone could not restore the requested accuracy. At the first failing standard endpoint a static tensor train still fits at bond four. By time .2 **every bond-four MPO necessarily misses 1%**, even with perfect integration. The residual in the local projected equations understated the physical relative residual by a factor of about 2,346 at that time.

![Five-spin accepted errors and residuals alongside required spatial ranks](diagnostics/failure.png)

The dashed lines show 1% in panel a and the coupled solver's maximum storage cap in panel c. Physical time runs continuously in A, with $V=.5$. Panel b uses accepted standard steps. The seven- and nine-spin lower bounds coincide at most of the plotted times.

## Small-step and capacity checks

The first 16 steps follow [the frozen stress schedule](../dynamical_markov/spatial_controls.py) exactly, with opening duration .001, relative SVD threshold $10^{-7}$ and storage cap 12. The opening retains rank four. The refined trajectory keeps precisely this opening and divides every later coarse step into eight. Both start at the all-zero product. Errors are signed global Frobenius distances in fractions.

| Time | Standard | Eight substeps | Lower bound at 4 | TT-SVD at 4 | TT-SVD at 8 |
|---:|---:|---:|---:|---:|---:|
| .1475789056 | .015154 | .013649 | .006152 | .007460 | .000856 |
| .2 | .026547 | .024696 | .013116 | .015816 | .002349 |

The standard run first missed 1% at .1475789056. The refined run first missed at .1264962048 on its finer grid. At time .2 the largest site-projected relative residual was $5.3799\times10^{-5}$ and the independently contracted [physical residual](../dynamical_markov/spatial_residual.py) was .126183. On the finer path the two were $7.7692\times10^{-6}$ and .125915. Projections on separate site spaces leave a large defect in the summed physical equation.

The independent observer forms positive roots of [sparse physical evolution](../dynamical_markov/reference.py). It interleaves each row spin with its column copy. On each cut $j$ let $s_{jk}$ be the descending singular values of the exact vectorization. The maximum over cuts of $\sqrt{\sum_{k>\chi}s_{jk}^2}$ lower-bounds every bond-$\chi$ approximation. Each TT-SVD entry instead comes from left-to-right truncation, explicit reconstruction, normalization and signed comparison. No reference, singular value or rank estimate enters either integrator.

## Larger chains

| Spins | Necessary cap at 1.2 | Lower bound at 20 | TT-SVD at 20 | TT-SVD at 32 | TT-SVD at 40 |
|---:|---:|---:|---:|---:|---:|
| 7 | 28 | .027350 | .036640 | .009358 | below $10^{-12}$ |
| 9 | 31 | .026641 | .048944 | .014610 | .005818 |

The necessary cap is the first single-cut bound strictly below .01. That condition alone cannot establish a pass. Adding the $2\times10^{-6}$ observer guard leaves these two necessary caps unchanged. At nine sites this calculation only checks the offline reference spectrum.

[The baseline coupled solver](../dynamical_markov/model.py) used its original positive opening and the original EXTENDED controller. On five spins its peak was .002936 through 1.2. At seven spins the older method first failed at time .7100703, with .054589 peak at 1.2, compared with .55206 for the fixed one-site method. At that final time the unavoidable cap-20 tail alone is .027350. On the seven-spin trial MINRES consumed 27.34 of 30.38 solver seconds and 67 of 144 projected solves missed tolerance. This was a single profile under shared machine load. There is no speed ratio against a failed path.

## Residual probes and a rejected preconditioner

[Measurements](diagnostics/residual.csv) · [Shared contractions](../compact_siip/defect.py) · [Force ablations](diagnostic_probes.py) · [Jacobi timing runs](diagnostics/jacobi.csv)

The physical probe contracts $\mathcal L(Y^2)$, $YV$ and $VY$ by a shared QR sweep without truncation. It accepts arbitrary row-major generator MPOs, including nonunitary jumps. A guard skips oversized contractions by raising a memory exception. The cheaper probe projects the residual **after velocity truncation** onto the two-site tangent. Removing the left and right Schmidt spans isolates the new directions at each cut. The remaining norm measures the defect in the retained one-site tangent. The table gives both absolute norms and relative defects, with a $10^{-12}$ denominator floor. The [tests](diagnostic_metric_test.py) check dense physical actions for the ring, S120 and fermion pump, the independent one-site projection and the original string-based physical residual.

At all 34 accepted five- and seven-site predictor states through .2, compare a 1% relative-defect warning against the full physical probe. This warning is separate from the signed-root target. The site equation missed all 17 large physical defects. The two-site probe detected all 17 with zero false alarms, costing a median 2.13 ms compared with 10.87 ms for full QR. At eight of these same states we also solved the coupled tangent equations from zero and compressed the velocity at three caps. The two-site check then missed five of 16 large defects out of 24 checks. It cannot certify the full physical equation.

| Five sites at .2 | Relative two-site defect | Relative full defect |
|---|---:|---:|
| Sum of site insertions | .11987 | .12618 |
| Coupled, velocity cap 4 | .30425 | .30462 |
| Coupled, velocity cap 8 | .01586 | .03204 |
| Coupled, velocity cap 16 | .00000321 | .03749 |

The [diagonal contraction](diagnostic_metric.py) computes $K_{ii}=2\operatorname{Tr}(Y B_i^2)$ from left and right environments. A Pauli basis element squares to $I/2$, so the same value applies to all four second-site Pauli indices. We tested the symmetric scaling $SKS$ with $S_{ii}=1/\sqrt{\max(K_{ii},.01\max_j K_{jj})}$. Both runs used the same cold MINRES budget of 48 iterations and relative tolerance $10^{-5}$. At .001, .01, .2, $\ln 2$ and 1.2 on the frozen five- and seven-site EXTENDED trajectories, total iterations across ten solves rose from **247 to 400**, with original-equation misses increasing from two to five. Median time for the ten forces rose from 1.065 s (1.049–1.093) to 1.186 s (1.173–1.211) over three alternating repeats. These timings include assembly, optional diagonal scaling, solve, residual recomputation and velocity compression. The separate diagnostic contractions are excluded. We rejected Jacobi scaling.

## Reproduction and table checks

Run from the repository root. BLAS uses one thread per process. The calculation is deterministic in double precision.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python3 -m transition_tdvp.adaptive_spatial_siip.diagnostic
python3 -m transition_tdvp.adaptive_spatial_siip.diagnostic_probes
python3 -m transition_tdvp.adaptive_spatial_siip.diagnostic_plot
~~~

The [audit](diagnostic_audit.py) rechecks all 274 scored trajectory snapshots, 245 reference roots and 1,152 complete cut spectra, recomputing lower bounds, clock identities and observed failures. Run it alone with `python3 -m transition_tdvp.adaptive_spatial_siip.diagnostic_audit`. In the endpoint table `common` marks the original coarse steps for the site controls, and the twelve physical checkpoints for the prior coupled solver. The coupled summary reports the largest stored bond across the trajectory. Per-step bonds and insertion residuals for that old backend are left empty. All static capacities are observer-only. The probe cost and the coupled control's dense scoring exports are excluded from integration timings.
