# Physical-ring SWSSB adapter and matched-accuracy study

The new adapter evolves the canonical root itself from the analytic uniform odd ensemble. The local physical index is two; XOR bond charges preserve the odd support exactly. The driver never receives the exact reference, a separately evolved density, or reference-derived forces. The density appearing in the RHS is an on-demand tensor contraction of the current root with itself.

For a normalized stored root and its orthonormal tangent frame B, the adapter solves `K v = b`, with `K v = B* (X Bv + Bv X)` and `b = B* L(X²)`. A common dimension factor is removed from both sides to keep the numerical scale independent of Hilbert-space size. This ring sector is diagonal, so the action is `2 B* diag(X) Bv`. Both the frame and the periodic channel contract physical tensors without a Hilbert-space vector or matrix. The production RHS reuses the fused channel contraction from the previous implementation. Its temporary symmetric-square bond is quadratic in the root bond and is compressed to the work cap before channel projection. This remains a significant polynomial overhead, and is not eliminated by the new Krylov solver.

The shared flexible GMRES replaces the positive-curvature test, fallback solver, and interval positivity search. Optional right product weighting uses one-site marginals of X², and the prior physical force is encoded into each new frame as a warm start. The final force has its radial component removed. Receipts retain the original projected residual, stored-force residual, source truncation allowance, iteration count, and intermediate bond. There is no witness state or polynomial positivity certificate on this route.

The common Bogacki–Shampine 3(2) integrator controls an embedded local root-distance estimate, normalizes the root, and increases a common cap when a stage's normalized TT-SVD truncation exceeds its local allowance. Each link keeps only singular vectors surviving that cap; no independent per-link error budget is implemented. Rejected steps leave the accepted root unchanged. The current driver first reduces a failing temporal step before increasing the cap. Older data without a `time_first` configuration entry use the earlier bond-first ordering; the study explicitly sets that ordering for its legacy tags, and `timefirst_*` tags exercise the new ordering.

Sign monitoring is conditional, through deterministic physical amplitudes plus the overlap with the uniform positive root. The returned negative-part norm is a lower bound and is not a positivity certificate. The tests detect a globally sign-reversed root. The root has full rank on its invariant odd support initially, so the ring does not require a separate opening stage; the excluded even support remains exactly zero.

## Accuracy protocol

Every accepted endpoint, including the early transient, is independently scored after evolution against a translation-lumped exact Markov reference for N ≤ 16. The score is `||X - sqrt(rho_ref)||_F`, retaining the root sign. The reported peak covers all accepted endpoints from zero to T = 8, including forced checkpoints 0.001, 0.01, 0.125, 0.5, 1, 2, 4, and 8. It is an observed discrete trajectory accuracy, not a bound between endpoints. Failed or budget-limited prefixes cannot pass a target for T = 8. The local `atol` is never identified with the global target.

At selected nodes, a dense offline Schmidt-tail lower bound and an attainable charge-preserving TT-SVD error quantify representation error at the actual retained cap. Those offline quantities do not guide evolution. Final roots are stored separately and rechecked by `ring_verify.py`; complete per-endpoint scores and all attempted-step receipts remain in compressed journals. Runs beyond N = 16 have only a deterministic translation-symmetry lower bound, and cannot be declared global-accuracy passes.

The rate grid is alpha = 0.15 and 0.30 in the absorbing regime, 0.44 near the transition, and 0.80 in the active regime. This is a finite-size trajectory experiment; it is not a new estimate of the transition point or a claim about Markov-length scaling.

## Components supported by the ablations

At N = 10 and alpha = 0.44, the original common-controller run reaches T = 8 with a peak signed error of 1.47e-5, 59 accepted steps and 1,145 matrix actions. These accuracy-matched comparisons support the following choices:

| Variant | Peak signed error | Steps | Projected matrix actions |
|---|---:|---:|---:|
| Product weighting + warm force | 1.47e-5 | 59 | 1,145 |
| Identity weighting | 1.46e-5 | 59 | 1,756 |
| Cold solve | 1.47e-5 | 59 | 1,582 |
| No conditional sign probes | 1.47e-5 | 59 | 1,145 |
| At most 8 directions, relative tolerance 1e-4 | 3.40e-5 | 60 | 976 |
| At most 48 directions, relative tolerance 1e-7 | 1.44e-5 | 59 | 1,539 |
| Work bond equal to state cap | 4.86e-5 | 60 | 1,179 |
| Fixed state cap 16 | 1.21e-3 | 91 | 2,707 |
| Fixed timestep ceiling 0.08 | 5.71e-5 | 104 | 2,201 |

The first, identity, cold, no-sign, shorter-solve, tighter-solve, thin-work, and fixed-timestep rows all pass the same 1e-3 global target. Tightening the Krylov tolerance by 100 adds work without a useful improvement at that target. The product weighting and warm seed are inexpensive and reduce matrix actions; they are worthwhile even though neither is needed for accuracy in this small case. Conditional probes are only called eight times and can be removed without changing this positive trajectory, but that does not establish safety of removing sign control for other models or more difficult trajectories. Using cap 16 fails the 1e-3 target and should not be presented as a speed improvement. The broader tolerance grid in `ring_ablations.csv` selects only complete paths meeting each global target.

A paired endpoint-force-reuse test keeps every other control fixed at N = 10, alpha = 0.44. With the 24-direction/1e-5 solver, reuse reduces fresh force evaluations from 256 to 198, matrix actions from 1,145 to 1,077, and measured time from 5.70 to 4.34 seconds; the peak error changes only from 1.4660e-5 to 1.4672e-5. With the 8-direction/1e-4 solver, evaluations fall from 260 to 201, actions from 976 to 908, and time from 4.25 to 3.63 seconds; peak error changes from 3.3976e-5 to 3.4208e-5. Both pairs retain the same accepted-step and rejection counts and pass the same 1e-3 global target. Reuse saves mainly source and frame construction because a warm first-stage solve often already needs very few matrix actions. It is optional (`reuse_endpoint_force=True`), invalidates on a cap change, and is benchmarked separately in `reuse_*` journals. These four measured times come from sequential paired runs, not the earlier timing samples.

The strict N = 14 experiments are instructive failures of efficiency. With a local tolerance of 1e-5 and cap 32, the critical run reaches only t = 1.864 in 120 seconds, although its peak error is 1.18e-4. At that endpoint the exact rank-32 Schmidt lower bound is 8.45e-5 and a same-cap TT-SVD achieves 1.19e-4. With local tolerance 1e-4 and cap 48, the run reaches t = 3.213 in 122 seconds, and its final 6.51e-5 error is close to the same-cap TT-SVD error of 6.08e-5. All projected linear solves converge in that latter run. These runs resolve substantially more accuracy than the requested 1e-3 target while paying for increased tensor rank. They do not demonstrate a Sylvester-solver failure, nor do they establish scalable matched-accuracy evolution to T = 8.

## Complete paths beyond the small validation case

The final numerical roots of the budget-limited runs were continued without consulting the reference. Those explicitly named `extended_*` runs reset the warm force and time controller, retain the stored root and physical time, and include all prefix and continuation steps and costs in their reported error. Their receipts preserve the original journal verbatim and identify the restart. They are connected numerical trajectories, although their controller history is not identical to an uninterrupted run.

| N | alpha | Setting | Complete T | Peak signed error | State cap | Total seconds |
|---:|---:|---|---:|---:|---:|---:|
| 14 | 0.44 | Fixed cap, local 1e-4, continued | 8 | 5.998e-4 | 32 | 150.0 |
| 14 | 0.44 | Adaptive cap, local 2e-3, continued | 8 | 2.994e-3 | 32 | 95.2 |
| 14 | 0.15 | Adaptive cap, local 2e-3, continued | 8 | 6.609e-3 | 32 | 115.3 |
| 14 | 0.30 | Adaptive cap, local 2e-3 | 8 | 2.872e-3 | 32 | 30.3 |
| 14 | 0.80 | Adaptive cap, local 2e-3 | 8 | 8.563e-3 | 32 | 15.9 |
| 16 | 0.15 | Fixed cap, local 1e-4, continued | 8 | 4.284e-4 | 32 | 148.6 |
| 16 | 0.15 | Adaptive cap, local 2e-3 | 8 | 1.293e-3 | 32 | 87.0 |
| 16 | 0.80 | Fixed cap, local 1e-4 | 8 | 6.528e-4 | 32 | 110.8 |
| 16 | 0.80 | Adaptive cap, local 2e-3 | 8 | 8.565e-3 | 32 | 58.4 |

Two additional N = 10 trajectories continue to T = 24 with the current time-first controller and local tolerance 1e-4: alpha = 0.44 has peak error 1.695e-4 (17.4 seconds), and alpha = 0.15 has peak error 2.086e-4 (21.1 seconds). Both pass the 1e-3 observed trajectory target, including their early transient. These longer tests have full rank 32 across the central cut, and therefore test integration robustness rather than large-system representation scalability.

The N = 16 absorbing alpha = 0.15 path is the clearest robustness improvement: the previous archived cap-32 run had peak error 0.0454, whereas the shared solver and fixed-cap controller achieve 4.28e-4 at the same cap. The final attainable TT-SVD error is 3.93e-4. Thus this earlier failure was not forced by the representation at that cap. The experiment changes several numerical components together and does not isolate a single causal fix.

The successful fixed-cap paths show that strict local compression rejection is unnecessary once a sufficient cap has been calibrated for the requested global accuracy. The fully adaptive controller can overresolve and substantially delay these paths. Its new time-first rejection ordering did not by itself resolve that cost: the tested N = 14 critical and N = 16 absorbing paths remained budget-limited prefixes. Treat cap adaptation as a practical allocation option, and retain the independently calibrated fixed-cap route. Conversely, these N ≤ 16 successes do not establish a large-N fixed-accuracy scaling law. The quadratic intermediate square and growing root ranks still limit the current implementation.

## Data and reproduction

`results/ring_summary.csv` records all completed and failed experiments. `ring_matched.csv` compares complete T = 8 trajectories meeting 1e-3 and 1e-2 with the best matching archived previous S-II-P runs. `ring_ablations.csv` filters each component variant by the same target. `ring_audit.csv` records independently rechecked final errors, Krylov work, unconverged stages and final representation diagnostics. Historical and current wall times were obtained under different process loads; they are approximate cost observations, and matrix-action counts are the more stable overhead comparison.

Run from the repository root with one BLAS thread:

```sh
env OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m pytest -q transition_tdvp/unified_siip/ring_test.py
env OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m transition_tdvp.unified_siip.ring_study base_10_0.44 identity_10_0.44 short_solve_10_0.44
env OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m transition_tdvp.unified_siip.ring_verify
```

Cases are explicit in `ring_study.cases()`. The registry includes unrun cases for reproducible follow-up; only cases with a valid journal and final snapshot are evidence. Cached valid journals are not silently replaced. Removing an individual new-package result pair reruns that case. The three focused tests independently compare the projected force to an explicitly assembled tangent equation, verify the normalized truncation metric and exact charge support, and catch an opposite-sign root.
