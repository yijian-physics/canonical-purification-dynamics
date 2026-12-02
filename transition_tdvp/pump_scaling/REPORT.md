# Fermion pump: longer physical-site trajectories at fixed global accuracy

The improved root-only implementation reaches **32 physical sites through `T=24` in both pump regimes and through `T=128` for the original pump**, including the early transient, with maximum signed-root error upper bounds **0.009635 for the original pump** and **0.0008431 with independent onsite gain γ=1**. These meet separate global targets of 1% and 0.1%. The original run uses state/work bonds 44/66; the onsite-gain run uses 24/36. The numerical state is always the physical-site root `X`, with `ρ=X²`.

This extends the measured accuracy frontier, but **does not resolve arbitrary-size scalability**. The 64-site onsite-gain run stops at `t=2.97` after its 400-second evolution budget and already misses 0.1%. Its reference root is representable much more cheaply, so instantaneous root representation cannot explain the whole remaining bottleneck. The fastest successful method is a structured current-root force closure derived from the pump, not a converged solution of the full projected Sylvester equation.

[Run and reproduce](reproduce.md) · [All trajectories and timings](results/trajectories.csv) · [Fixed-target comparison](results/accuracy_targets.csv) · [Representation evidence](representation.md) · [Force ablations](numerics.md) · [Branch-aware coefficient derivation](gaussian_lift.md)

## What counts as a successful trajectory

The model has open-chain jumps `c†_j+c†_{j+1}`, optionally supplemented by independent `sqrt(γ)c†_j`. Every run begins at the vacuum at `t=0`. A separate positive finite-channel step opens rank to `t=1e-4`; all subsequent states are produced by physical-site tensor evolution. The coefficient matrices contracted from `X` are temporary stage data. No density matrix or covariance trajectory is independently propagated, and no exact-time root enters the force, acceptance test, or retraction.

The measured error is `||X(t)−sqrt(ρ_exact(t))||F` with its sign retained. An independent Gaussian Schmidt construction supplies a reference and an explicit truncation radius. Every accepted endpoint, including the opening and transient, receives a lower/upper error interval. A pass requires reaching the full horizon and keeping **all upper bounds** below the specified global target. The local integration tolerance is not the global target. Neither the interval nor the endpoint sampling certifies binary64 rounding or continuous-time errors between endpoints. Rejected proposals do not replace the accepted root.

Evolution time excludes the independent observer, whose cost is reported separately. Timings use one BLAS thread per process on a shared workstation; they are measurements, not fitted scaling exponents. Failed and budget-limited experiments remain in the archive. A refined measurement of one saved checkpoint is kept separate from the original full-path journal.

## Fixed-accuracy long-time results

All rows below evolve from the vacuum through `T=24` unless marked incomplete. The original and onsite-gain regimes must be compared at their respective fixed targets; combining them would conceal an accuracy change.

| Model | Sites | State/work cap | Local tolerance | Maximum signed upper bound | Evolution / observer seconds | Result |
|---|---:|---:|---:|---:|---:|---|
| Original | 8 | 32/48 | 1e-4 | 0.0008912 | 45.39 / 2.23 | Pass 0.1%; support projection enabled |
| Original | 12 | 24/36 | 1e-4 | 0.008089 | 16.97 / 5.17 | Pass 1% |
| Original | 16 | 32/48 | 3e-4 | 0.006719 | 53.57 / 10.37 | Pass 1% |
| Original | 32 | 32/48 | 3e-4 | 0.017809 | 184.80 / 45.81 | Miss 1% |
| Original | 32 | 40/60 | 1e-4 | 0.011043 | 341.32 / 72.94 | Refined worst checkpoint confirms miss 1% |
| Original | 32 | 44/66 | 1e-4 | **0.009635** | **422.13 / 71.50** | **Pass 1%** |
| Onsite gain γ=1 | 16 | 24/36 | 3e-5 | **0.0005235** | **57.47 / 8.98** | **Pass 0.1%** |
| Onsite gain γ=1 | 32 | 24/36 | 3e-5 | **0.0008431** | **172.24 / 34.18** | **Pass 0.1%** |
| Onsite gain γ=1 | 64 | 24/36 | 3e-5 | 0.001466 | 400.36 / 134.67 | **Incomplete at 2.9696; misses 0.1% on prefix** |

The original N32 bond44 run takes 126 accepted steps with no rejected trials. The onsite-gain N32 run takes 184 with no rejections. Both use zero projected corrections. The original bond44 run uses relative state/force tail budgets `1e-6/1e-7`; the successful onsite-gain runs use fixed caps without that pruning. These controls were tuned empirically against independent measurements, not chosen by an online global-error certificate.

![Signed-root errors from the opening through long times](figures/signed_path.png)

![Complete trajectories at matched targets](figures/fixed_accuracy.png)

The figure shows the fastest measured complete path for each size and target, including explicitly labelled predictor variants in the linked table. Missing points are not successes. The N8 row retains the optional dark-support projection and a stricter target than the N12 row, so their timings do not form a common-control size scaling. The optimized N12 path is faster than its archived 96.07-second predecessor at the same 1% target, but its terminal root differs by 0.001376: the combined revisions are a matched-accuracy improvement, not an identical-trajectory claim. The N8 predecessor includes a cold restart and a slightly different accepted mesh. [Paired reruns](results/final_small_pairs.json) The original bond40 worst endpoint was initially unresolved at 1%; increasing only its observer bond to 256 yields `[0.01013306,0.01014329]`, proving a miss without modifying that state.

## Beyond the slow relaxation time

For the original N32 model the smallest positive gain rate is `0.00963055`, giving an occupation relaxation time of `103.84`. The corresponding root hole amplitude decays on time `207.67`. Thus `T=24` alone is not a late-relaxation test at that size. A continuation of the successful physical root, preserving every earlier score and all costs, reaches **T=128** with peak signed upper bound **0.00963484** and terminal bound **0.00686351**. This is about 1.23 occupation relaxation times and 0.62 root-amplitude decay times; it does not establish the asymptotic stationary-state limit.

The unchanged `max_dt=1` controller uses 104 additional steps after T24, all at that ceiling and all with bond44. Its terminal embedded error is `1.32e-8`, well below the local `1e-4` tolerance. Total evolution/observer costs are **793.31/117.30 seconds**, including the full prefix; the post24 evolution alone costs 371.18 seconds. The two short cold continuations and their exact prefixes are recorded explicitly. This motivates testing the ceiling, but a small error at the current step does not establish stability at a larger step. [Full continued trajectory](results/long_n32_g0_complete.json.gz)

The matched `max_dt=8` ablation retains the same root/work caps, force, tail budgets, local tolerance and global 1% target. It reproduces the baseline through T8, but subsequently rejects 28 trials and spends 601.06 seconds of evolution to reach only `t=65.9146`; the planned T128 path is incomplete. Its retained prefix still has maximum signed upper bound `0.00963484`. **The larger ceiling is not a throughput improvement and is not the recommended default.** The original one-unit ceiling stays enabled. After T24, the larger-ceiling run needs 168 fresh forces and 175.27 seconds to reach65.91; the baseline reaches the slightly later T66 in127 forces and140.93 seconds. Late proposals oscillate between accepted steps near1.39 with embedded error3.5e-5 and rejected steps near1.77 with error1.06e-4. All these rejections concern time error, not positivity. This identifies controller oscillation empirically, without proving a linear stability threshold or that an implicit method would be cheaper. [Matched late-prefix comparison](results/longtime_dt_ablation.json)

![Late-time step-ceiling comparison, including the incomplete larger-ceiling run](figures/late_time.png)

The upper-bound jump at t68 comes from the observer switching from reference bond64 to32, increasing its truncation radius from2.56e-5 to9.76e-4. It is a change in measurement resolution, not evidence of a jump in the evolved root.

## Representation versus numerical overhead

Exact Gaussian Schmidt spectra bracket the bond needed to approximate the reference root at twelve sampled times from `1e-4` to `24`. A single-cut discarded tail gives a necessary floor; the sum of all cut tails gives a constructive TT approximation bound. These are sampled spatial representation bounds, not optimal TDVP path ranks or positivity-constrained rank bounds.

| Sites | Original: target 0.1% | Original: target 1% | Onsite gain: target 0.1% |
|---:|---:|---:|---:|
| 8 | 23–24 | 13–14 | 7–10 |
| 16 | 36–43 | 17–20 | 7–10 |
| 32 | 44–65 | 18–30 | 7–11 |
| 64 | 50–91 | 19–38 | 7–12 |

At the worst endpoint of the original N32 bond32 trajectory, its error is `[0.01598,0.01781]`, while an independently constructed same-bond approximation has error at most `0.007572`. At the worst endpoint of onsite-gain N32 bond16, the evolved error is `[0.001723,0.001997]`, while the same-bond constructive bound is `0.0001372`. Those misses cannot be explained by a universal inability to store an accurate instantaneous root at those bonds.

The successful original N32 bond44 path still has worst upper error `0.009635` against a same-bond constructive bound `0.002807`. The successful onsite-gain N32 bond24 path has upper error `0.0008431` against `7.41e-6`. This excess includes tangent-space restrictions, force compression, off-manifold closure error, time discretization and accumulated retractions; it is not an additive error decomposition. Increasing storage helps the path, but should not be described as a newly discovered representation lower bound.

![Reference storage brackets versus evolved storage](figures/representation_overhead.png)

## Simplified algorithm and measured removals

1. Apply the separate positive opening from the incoming vacuum. Its new support fixes the positive branch before smooth evolution.
2. At each stage contract the current root's physical covariance `C` and signed cross moment `S`. For the recommended predictor solve the small coefficient Sylvester equation `CK+KC=(SG+GS)/2`, where `G` is the pump gain Gram matrix. Restrict the original model's coefficient solve to its known bright subspace.
3. Apply the resulting pair generator to `X` and project into its real Hermitian two-site tangent frame. Remove the radial component and compress to the separately specified force work bond.
4. Use the existing embedded BS3(2) controller in `sqrt(t)`, reuse the accepted endpoint force, and retract in a real Pauli gauge. Optional tail budgets allocate fewer active ranks under the cap. Retain conditional local sign probes.
5. For an optional correction, form `b=P L(X²)` and `A(v)=P{X,v}`, then minimize the projected residual in a short span beginning with `A(b−Av0)`. A small SVD and optional relative norm ball bound the correction. This requires no preconditioner. Ordinary GMRES remains an explicit comparison mode.

The successful default has **zero such corrections**. It therefore skips unused source assembly and residual actions and reports `converged=None`, not a false solver convergence. An exact ambient Gaussian force need not solve the finite projected equation after tangent projection. The method remains a pump-specific inexact S-II-P route; the fully projected solver is retained and tested but has not demonstrated a competitive large-size, long-time accuracy frontier.

| Component or change | Evidence and decision |
|---|---|
| Skip unused source and `Av0` at zero corrections | Original N8 through T8: **68.98 → 8.014 seconds**, identical accepted times and error intervals, terminal root distance `9.6e-16`. Keep. |
| Real Pauli rounding and direct tangent decoding | Avoid unconditional Hermitian bond doubling, repeated norm sweeps and a physical/Pauli round trip. Dense-equivalence and complex-gauge tests pass. Recorded root-rounding microbenchmarks are 6–7 times faster, with root differences below 2e-15. Keep. [Measured inputs](results/kernel_profiles.json) |
| Short range-filtered correction | At onsite-gain N12, cap16/work24, T8, changes peak `0.001299 → 0.000735`, at higher cost. Useful optional accuracy control, not necessary for the successful bond24 long paths. |
| Larger physical step ceiling | Original N32: max_dt1 completes T128; max_dt8 stops at65.9 with28 retries. Keep the default ceiling1; do not infer safe large steps from a tiny late embedded error. |
| Larger work bond alone | Onsite-gain N16, state cap16: work24 gives `0.001340`; work48 gives `0.001656` and seven retries. Both miss 0.1%. Do not increase indiscriminately. |
| Larger stored-state cap | Onsite-gain N16/N32 at cap24/work36 meet 0.1%. Retaining the evolving root matters separately from force workspace. |
| Extra dark-support projection | Original N12/N16/N32 successful paths omit it. Keep optional; do not charge it to an unavoidable force solve. |
| Tail pruning | Reduces startup ranks and work; later ranks can return to the cap. Used in original N32 success, but no matched evidence that it alone resolves long-time accuracy. Optional. |
| Strict cross-moment positivity or positive-Gaussian substitution | Stops or destabilizes accurate low-error trajectories. Reject as defaults. |
| Full witness/certificate every stage | Absent from the successful route. Local sign probes are useful rejection checks, not a global positivity proof. Independent signed scoring remains necessary for the reported accuracy claims. |

Removing unused source work leaves real numerical overhead. In the successful original N32 run, current-root predictor construction/projection costs 132.42 seconds, force rounding 111.08 seconds and frame construction 13.47 seconds of 422.13 total. The rest includes state additions, retractions, local controls and opening. For onsite-gain N32 those three costs are 36.97, 69.64 and 5.22 seconds of 172.24. The code still contracts all pair moments, solves dense `N×N` coefficient equations, and constructs spatial pair-operator rails whose ranks can grow with size: the original N32 run reaches pair-operator bond 66, even though the stored root cap is 44. Polynomial cost at fixed tensor bonds is not linear scaling in site count. The 64-site prefix is therefore retained as a measured unresolved limit, not extrapolated into a successful long trajectory.

## Why the more exact Gaussian formula was not promoted

For a general positive Gaussian root, the exact coefficient satisfies `SK+KS=G−(GC+CG)/2`, with `S=sqrt(C(1−C))`. The old coefficient agrees on the exact commuting vacuum path but not on a rotated Gaussian state. The new implementation fixes that discrepancy to approximately `1e-15` in dense Sylvester tests.

Used directly after finite-rank compression, however, the positive square root loses the sign of small negative hole amplitudes. The N8 onsite-gain path then develops signed-root error `0.07957` and stops near `t=5.95`. A measured-cross version stops even earlier on tiny negative-cross defects. These are documented failures, not recommended controls.

The optional **signed hybrid** retains the old response to the measured `S` and adds only the noncommuting Gaussian correction. It is exact on positive Gaussian inputs and remains stable on the tested long paths. Its onsite-gain N32 peak `0.0008427` and 175.95-second cost are essentially the legacy result, and the original N16 peak is slightly worse. It corrects the general formula without establishing a vacuum-path accuracy or performance advantage. See the [derivation and branch tests](gaussian_lift.md).

## Validation and scope

The repository regression passes **569 tests and four executable benchmark drivers**. New tests cover equivalent tensor kernels under complex gauges, the full projected equation against a dense source, scale-stable bounded corrections, noncommuting Gaussian forces, signed branch response, source-elision equivalence and independent-reference intervals. The reference-free production command is smoke-tested separately. [Regression log](results/regression.txt)

The [journal audit](results/verification.json) covers **31 journals, 3,747 accepted receipts and 62 independently rescored worst/terminal roots**. It checks accepted and rejected clocks, full score coverage, peaks, call counts, cumulative costs and inherited continuation prefixes. Worst and terminal roots are independently rescored. Prior sealed studies retain their original checksums. The current evidence supports the stated 32-site trajectories and identifies avoidable numerical work. It does not establish a scalable generic projected Sylvester solver, global positivity from local probes, or long-time success at 64 sites.
