# Off-critical SWSSB ring

With one set of numerical controls, the physical-site algorithm reaches `t=8` at 20 sites for the absorbing rates α=0.15 and 0.30 and the active rate α=0.80. The peak global signed-root errors are **0.004447, 0.007082 and 0.003212**, respectively, meeting the common 0.01 target. The controls are state/work caps 20/40, local tolerance `8e-4`, and a relative residual tolerance of `1e-5` with 96 allowed Krylov iterations. Each run starts with the uniform odd ensemble. The local physical index has two diagonal amplitudes and XOR charges preserve odd support. The initial root has full rank within this invariant support. The benchmark scores every accepted endpoint against an independent translation-lumped continuous-time Markov reference. Time discretization between these endpoints and numerical error in the reference remain outside this measurement.

The production force solves the projection of `{X,F}=L(X²)` in the orthonormal two-site tangent frame. The supplied generator acts on a temporary symmetric-square contraction of the current root compressed to the work cap. A common scaling on both sides controls the norm of small diagonal elements. The solver uses the identity metric, the preceding force as an initial guess and the shared short-recurrence MINRES implementation. The final solver residual refers to the projected equation with this compressed source. Source truncation and the final force cut are recorded separately. Normalized retraction recovers its norm and actual discarded distance from the last orthogonal core and the discarded weight, avoiding an extra QR sweep. The reference is evaluated after evolution. Its exponential memory cost limits independent verification at larger sizes.

At 6, 10 and 14 sites the same settings pass every rate to `t=4`. These runs use state/work caps 16/32, local tolerance `5e-4`, relative force tolerance `1e-3` and at most 24 Krylov iterations. At N14 the peak errors are 0.004646, 0.003748 and 0.002485 in order of increasing rate. All fresh solves meet the requested residual. The corresponding identity-metric GMRES baseline gives the same peaks to the displayed precision and has the same counted Krylov actions. The shared MINRES implementation uses a fixed number of long vectors. Together with simpler retraction and removal of the previous post-cut audit, measured evolution times change from 5.63/7.11/6.07 seconds to 4.01/4.96/3.48 seconds. These are whole-implementation timings on a shared host.

| N20, T8 | Force relative tolerance | Iteration budget per solve | Peak signed error | Same-bond TT-SVD error at worst time | Counted Krylov actions |
|---|---:|---:|---:|---:|---:|
| α=0.15 | 0.001 | 36 | 0.041842 | 0.003056 | 3458 |
| α=0.15 | 0.00001 | 96 | **0.004447** | 0.004119 | 9210 |
| α=0.30 | 0.001 | 36 | 0.014808 | 0.004363 | 2068 |
| α=0.30 | 0.00003 | 64 | **0.007090** | 0.006415 | 7117 |
| α=0.30 | 0.00001 | 96 | **0.007082** | 0.006415 | 8587 |
| α=0.80 | 0.001 | 36 | **0.003233** | 0.002958 | 1974 |
| α=0.80 | 0.00001 | 96 | **0.003212** | 0.002958 | 4867 |

The budget column limits Krylov iterations. The action count includes the extra operator calls that check the residual and initialize a warm solve. All rows use state/work caps 20/40, local tolerance `0.0008`, a physical step ceiling of 0.4 and the same endpoint-force reuse. For the successful α=0.15 run, four fresh solves stop at the iteration limit, with a maximum measured residual of `1.27e-5`. At α=0.30 all 244 fresh solves meet the requested `3e-5` tolerance in the successful tighter run. An independently truncated reference at the worst time gives a constructive upper bound on representation cost at the numerical bond. It need not trace an admissible TDVP trajectory.

The α=0.15 control with relative tolerance `0.01` and a 12-iteration budget has peak error 0.1459. Increasing the state cap to 24 while retaining relative tolerance `0.001` gives peak 0.03676, even with a tighter time tolerance and zero flagged solves. At this rate a tighter force solve improves the global path far more than these changes to storage and time control. For the successful tight α=0.15 run the single-cut floor at the worst state is 0.002118. The preserved [off-critical rank study](../offcritical_siip/results/ring_rank.csv) brackets sampled N20 storage for the 1% target at 10–15, 10–19 and 10–15 for the three rates. Source compression can still require an intermediate bond quadratic in the physical root bond.

With the same conservative controls at **22 sites**, the α=0.15 trajectory reaches `t=8` with peak error **0.005527**, same-bond attainable error 0.005037 and cut floor 0.002427. It takes 10,296 counted Krylov actions, 105.75 seconds of evolution and 15.08 seconds for the observer. Five fresh stages reach the iteration cap with a measured residual above `1e-5`, peaking at `2.78e-5`. The independent reference explicitly expands the finite-ring probabilities and grows exponentially with N.

To reproduce the small-size suite and the tight absorbing control from the repository root, set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1`, then run

```sh
python3 -m transition_tdvp.general_offcritical.ring_study --n 6 10 14 --time 4 --cap 16 --atol .0005 --iterations 24 --rtol .001 --seconds 75
python3 -m transition_tdvp.general_offcritical.ring_study --n 20 --alpha .15 --time 8 --cap 20 --atol .0008 --iterations 96 --rtol .00001 --seconds 170
```

The compressed `results/ring_*.json.gz` files contain each proposed step, all physical accepted clocks, independent signed scores, solver and truncation receipts, and the independent observer time. `ring_test.py` constructs the full tangent matrix separately on six sites and compares its explicit dense solution against the physical-site force returned through the production API.
