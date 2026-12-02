# Unified S-II-P for the S120 chain

The adapter evolves the Hermitian root `X` on physical doubled sites from the polarized product vacuum. Every stage obtains its source from the current `X²`. The independent finite-channel reference is used only by `spin_study.py` after acceptance. No reference density, root, spectrum or error is supplied to the controller.

`gamma=0` is the original S120 chain. `gamma=1` adds independent onsite dephasing in the common jump basis and removes the dark direction in the initial one-flip block. This tests one explicit detuning, not every possible perturbation.

## Implementation

The two-site real Hermitian tangent frame gives `K v = b`, with `K=B*{X,Bv}` and `b=B*L(X²)`. Both sides are scaled by `2^(N/2)` for arithmetic range. The common flexible GMRES solves this projected equation; the previous force, re-encoded in the new tangent frame, is its initial guess. The optional existing counter metric acts only on the correction directions. A real Pauli retraction and radial removal keep the force tangent to the normalized Hermitian root.

`projected_source` contracts `B*L(X²)` directly. Its local operator is the generator's three-state auxiliary index composed with left multiplication by `X`, acting on the other copy of `X`. The auxiliary bond is `3χ`; constructing the source first would require `3χ²`. This is an exact contraction, with no compressed-square bias. Small dense force tests and a direct comparison to the materialized source verify it.

The common controller uses embedded BS3(2), physical time `t=s²`, and optional Lawson propagation by the exactly applicable commuting channel. This channel is applied to `X` and tangent increments inside the integrator. It does not evolve an independent density matrix. Rejected steps preserve both `X` and its force seed; the controller reduces time steps and increases the root bond when needed.

A single real Pauli TT-SVD now computes the normalized root and its compression distance. If `d²` is the accumulated discarded squared mass and `k` the retained norm, the squared normalized distance is `2d²/[(k²+d²)(1+k/sqrt(k²+d²))]`. Orthogonality of successive TT-SVD discarded parts makes this the actual distance, up to arithmetic error, rather than a sum of local bounds. It removes the previous separate norm and distance QR sweeps over large Lawson block sums. The regression test compares the returned distance to an explicit Frobenius distance.

Rank opening remains a separate positive conditional-factor Gram construction, with the physical one-flip correction. Its compression distance is charged to bond control. This finite-window approximation still needs convergence testing with opening time and factor bond. It does not solve the later force equation.

Conditional sign control checks three contracted two-site roots, with a Frobenius-contracting partial trace. Their negative eigenvalue mass gives a necessary positivity defect. These probes can reject an observed wrong branch but cannot establish global positivity. Optional reuse of the accepted BS3(2) endpoint force saves a fresh solve at the identical next starting state; changing the bond invalidates that reuse. The default uses no independently propagated witness, global spectral certification, balancing, excitation predictor, or ambient Sylvester residual audit. The predictor and sign checks remain explicit ablation switches.

## Measurement protocol

The target is the maximum signed Frobenius root error over every accepted state from zero to the requested horizon. The study reports errors against a stable finite Kraus-factor SVD for `N<=8`. At larger sizes it reports independent lower/upper intervals from excitation sectors, stationary comparisons and reduced blocks. An interval crossing the target is unresolved. An incomplete trajectory never qualifies for a horizon-level accuracy comparison.

The local embedded tolerance is not a global guarantee. The candidate sweeps vary that tolerance, then retain only complete paths whose observed maximum satisfies the common global threshold. Observers run outside the evolution budget. Timing includes opening, all rejected steps, force solves and sign checks, and excludes independent scoring. Runs share the host with other model studies, so small wall-time differences should not be interpreted as reliable speedups. Checkpoints include `.001,.01,.125,.5,1,2,4,8`; no claim is made about a continuum supremum between accepted states.

Raw compressed JSON journals contain each accepted/rejected receipt, the full adapter/configuration, independent scores and timings. Worst-error and terminal tensor snapshots are retained for the later runs. `spin_verify.py` audits monotone acceptance, peak scores, horizon status, and independently rescores those saved roots. Earlier development records lack `source`, `fast_round`, `time_first` or `positivity_tol`: their respective settings were materialized source, three-sweep rounding, bond-first rejection and a sign threshold equal to local tolerance. Direct-source records before the final series use three-sweep rounding, bond-first rejection and the then-current ten-times-local sign threshold. Final and match records contain explicit current settings.

## Results and limits

The complete raw and aggregated results are in [results/spin](results/spin). The shared [comparison table](results/accuracy_targets.csv) selects candidates by whole-trajectory accuracy rather than by local tolerance.

Direct source contraction agrees with materialization to relative errors below `1.2e-15` in the tested fixed-`χ=8` examples. A small interleaved timing experiment gave `N=8`: 7.1 ms direct versus 25.8 ms materialized, and `N=16`: 19.0 ms versus 178.5 ms. At `N=4`, materialization was slightly faster. These source-only measurements support the memory and contraction change, not an end-to-end speedup claim.

The initial source-only series completed the off-critical `N=8` trajectory through `t=8` with maximum signed error `5.62e-4`, peak bond 6, 35 accepted steps and 707 matrix-vector products. Critical `N=8` at local tolerance `.003`, maximum bond 8, was still at `t=.1632` when its 120-second evolution budget expired, with peak error `.00228`. That prefix is not a successful long-time test.

The optimized final off-critical `N=8` run reproduces that same signed-error trajectory and 707 matrix-vector products in 20.1 seconds. The critical `N=8` run at local `.001`, maximum bond 8, now completes `t=8` with peak error `.002307`; a looser `.01` run uses peak bond 6 and completes with error `.006968` in 19.3 seconds. Thus the latter meets the global `.01` target, but neither meets `.001`.

The critical miss at bond 8 is substantially representational. At the worst `N=8` time `.1108`, the exact reference has a single-cut rank-8 lower bound `.001261`, already exceeding the `.001` global target, and a root TT-SVD error `.002225`, close to the evolved error `.002307`. At `N=6`, the corresponding evolved and TT-SVD errors are `.001328` and `.001297`. At the same `N=8` time, bond 12 admits TT-SVD error `.000702`. At the underresolved wide-run endpoint, bond 12 admits TT-SVD error `.000160` whereas the evolved error is `.001129`, separating force-solver error from a representation obstruction there. These reference-only calculations are archived in `representation.json` and never enter adaptation.

Loosening the projected solver to relative tolerance `1e-3` produced apparently good small-chain results but failed to control the early transient at `N=6,8`. The force tolerance and the embedding estimate therefore cannot be treated as interchangeable. At least the tested critical early transient needs a sufficiently resolved projected force, independently of the chosen time step.

Increasing the critical `N=6` cap to 12 succeeds through `t=8` at global error `4.13e-4` in 13.4 seconds. The corresponding `N=8` attempt used a 12-iteration Krylov cap and stopped at `t=.02277` after 202.7 seconds. It failed to converge the projected equation in 396 of 452 stages, with median relative residual `.00253` against the requested `1e-5`. That experiment identifies an inadequate force budget; it does not establish a fundamental failure at bond 12.

The targeted follow-up retained the same physical setup, opening, local tolerance and maximum bond 12, increased the Krylov budget to 36, and enabled the independently checked endpoint reuse. It completes the critical `N=8` trajectory through `t=8` with peak signed error `9.8087e-4`, 46 accepted steps, 12 rejected proposals, 171 fresh force calls and 1833 matrix-vector products in 65.90 seconds. Only one fresh solve missed its requested relative tolerance, by reaching `1.23e-5`; the median was `5.46e-6`. At the worst time, reference TT-SVD at bond 12 gives error `.0007405`, against evolved `.0009809`. Both sufficient representation bond and sufficient projected-force resolution are needed; increasing either one alone did not meet the strict target in the tested cases. This is a successful global `.001` test through `N=8`, with limited margin, not evidence of success at arbitrary system size.

The matched `N=4, gamma=0` ablations are in [matched_ablations.csv](results/spin/matched_ablations.csv). At global target `.001`, Heun at local `.0003` achieved `4.36e-4` in 1.78 seconds, fixed bond 8 achieved `4.31e-4` in 1.82 seconds, and an identity metric with a deeper 36-iteration solve achieved `4.40e-4` in 2.53 seconds. Explicit propagation at local `.0003` achieved `5.34e-4` in 5.94 seconds. The default BS3(2) adaptive-cap path achieved `4.35e-4` in 3.71 seconds. Thus higher integration order, the counter metric and bond adaptation are not individually indispensable on this small case. Those separate ablations do not prove that removing all of them simultaneously remains accurate. Removing sign checks gives the same benign trajectory; this cannot justify removing branch monitoring on more demanding states.

The matched endpoint-reuse `N=8, gamma=1` run completes in 35 accepted steps with peak error `5.6187e-4`, 107 fresh force calls plus 33 cached stages, and 640 matrix-vector products in 11.85 seconds. Its baseline uses 140 fresh force calls and 707 matrix-vector products. Both satisfy the same `.001` global target.

Final-kernel large-system tests used a 20-second budget and requested `T=.125`:

| N | gamma | Time reached | Peak error interval | Evolution seconds |
|---:|---:|---:|---:|---:|
| 16 | 0 | .0028 | [.000429, .14837] | 20.74 |
| 16 | 1 | .001683 | [.000150, .13172] | 20.83 |
| 32 | 0 | .0004955 | [.000811, .05155] | 23.34 |
| 32 | 1 | .0007144 | [.000414, .11315] | 20.25 |

These are unresolved, budget-limited prefixes. A full proposal is completed before the budget is checked, explaining small wall-budget overruns. Larger-system interval scores and bounded-budget failures cannot establish scalable fixed-global accuracy. The algorithm has polynomial tensor contractions at fixed bond; the experiments must separately determine the bond and number of steps actually needed at fixed global error. This study does not infer a Markov-length law from those failures.

## Reproduction

From the repository root, use one BLAS thread per process:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m pytest transition_tdvp/unified_siip/spin_test.py -q
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m transition_tdvp.unified_siip.spin_study wide_deep_n8_g0 reuse_n8_g1
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m transition_tdvp.unified_siip.spin_verify
```

The final audit verified 57 journals and independently rescored 98 worst/terminal snapshots. All six S120 regression tests pass.

The `cases()` catalog exposes fixed/adaptive bonds, identity/counter metrics, warm/cold seeds, BS3(2)/Heun, Lawson/explicit propagation, sign checks, force tolerance, and direct/materialized source contractions. It does not automatically claim that an unexecuted case passed.
