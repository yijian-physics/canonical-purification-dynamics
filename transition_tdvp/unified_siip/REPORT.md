# Unified S-II-P: reduced overhead and measured accuracy limits

**The new implementation unifies the projected force solver, time stepping, bond adaptation and conditional sign control. It removes substantial numerical overhead and improves several finite-size trajectories. It does not yet establish scalable long-time evolution at fixed global accuracy for all three models.** The clearest remaining obstruction is the original pump and the larger coherent-model transient. Off-critical reference roots can be compact while the numerical evolution remains expensive.

The physical state is always obtained from the current root, $\rho=X^2$. Pump and S120 trajectories start at the physical vacuum/polarized product at zero with a separate positive opening. The ring starts at its uniform odd ensemble. Every subsequent force is computed in the physical two-site frame of the numerical stage. Independent references score accepted states and never update, accept or reject a numerical proposal.

[Algorithm and component choices](algorithm.md) · [Reproduce and run a root](reproduce.md) · [All trajectories](results/trajectories.csv) · [Fixed-target comparison](results/accuracy_targets.csv)

## What changed

* A common relative, restarted Arnoldi solver handles the projected Sylvester equation without a positive-curvature prerequisite or fallback to a second solver. It supports a short correction, a previous-force seed, and optional inexpensive model metrics. It records the original projected residual, including nonconvergence.
* Optional BS3(2) endpoint-force reuse skips rebuilding the frame and source for the next first stage. It passes the tested fixed-accuracy comparisons in all three models.
* Embedded BS3(2) controls time stepping; coherent models use square-root time after opening, and S120 supports exact Lawson transport. Rejected proposals leave the accepted root unchanged. Cold restarts preserve physical time and include the whole preceding trajectory in cost and error accounting.
* SVD truncation selects local ranks under a shared adaptive ceiling. Time error is resolved before increasing the ceiling. At maximum bond, the controller can retry a smaller step. Matched experiments also test a fixed ceiling without a strict intermediate compression gate.
* Conditional local sign probes have their own tolerance. A detected defect in the already accepted state stops the run explicitly, avoiding futile halving. The driver carries no persistent positive witness or expensive global positivity certification.
* S120 contracts the source directly into the tangent frame and computes normalization plus truncation distance in one Hermitian SVD sweep. The source's auxiliary bond drops from $3\chi^2$ to $3\chi$. The direct contraction agrees with materialization to approximately $10^{-15}$ in the measured tests.

The final two changes remove redundant contractions without changing the projected physical equation. In a source-only experiment at 16 sites and bond eight, direct evaluation took 19.0 ms versus 178.5 ms for materialization. On the off-critical eight-site S120 path, removing repeated norm/distance sweeps reduced measured evolution time from 104.2 to 20.1 seconds while preserving the signed-error peak and matrix-action count. These are measurements on a shared host; the small timing differences in other ablations should not be treated as reliable speed ratios.

## Completed trajectories at fixed global accuracy

The target is the maximum **signed Frobenius error of the whole root over every accepted endpoint**, including rank opening and transient checkpoints. The primary horizon is $T=8$. The local time tolerance is tuned independently; it is never equated with the global target. A budget-limited prefix cannot qualify as a completed trajectory. Bounds crossing a target remain unresolved. These measurements do not bound the continuum between accepted endpoints.

| Model and regime | Sites | Peak global signed error through $T=8$ | Stored bond | Interpretation |
|---|---:|---:|---:|---|
| SWSSB, transition reference $\alpha=0.44$ | 14 | $6.00\times10^{-4}$ | 32 | Passes $10^{-3}$ |
| SWSSB, absorbing $\alpha=0.15$ | 16 | $4.28\times10^{-4}$ | 32 | Passes $10^{-3}$; old same-cap path had $4.54\times10^{-2}$ |
| SWSSB, active $\alpha=0.80$ | 16 | $6.53\times10^{-4}$ | 32 | Passes $10^{-3}$ |
| Pump, original | 4 | $3.10\times10^{-4}$ | 16 | Final-controller example passing $10^{-3}$ |
| Pump, onsite gain $\gamma=1$ | 8 | $8.90\times10^{-4}$ | 16 | Passes $10^{-3}$ without reference-based acceptance |
| Pump, onsite gain $\gamma=1$ | 12 | $3.16\times10^{-3}$ | 16 | Passes $10^{-2}$ |
| S120, original, ceiling twelve | 6 | $4.13\times10^{-4}$ | 12 | Passes $10^{-3}$ |
| S120, onsite dephasing $\gamma=1$ | 8 | $5.62\times10^{-4}$ | 6 | Passes $10^{-3}$ |
| S120, original, ceiling twelve | 8 | $9.81\times10^{-4}$ | 12 | Passes $10^{-3}$ with a sufficiently resolved force |
| S120, original, ceiling eight | 8 | $2.31\times10^{-3}$ | 8 | Passes $10^{-2}$; representation itself prevents $10^{-3}$ at the worst transient |

All four ring rates, including absorbing $\alpha=0.30$, have completed $10^{-2}$ paths at 14 sites. The four observed peaks at that size, in rate order $.15,.30,.44,.80$, are $.00661,.00287,.00299,.00856$ for the coarse adaptive configurations. The stronger critical result above uses a fixed ceiling and tighter time control. [Full ring cases and ablations](ring.md)

Long-time checks extend the ten-site critical and absorbing ring paths to $T=24$, with peaks $1.69\times10^{-4}$ and $2.09\times10^{-4}$. Both four-site pump regimes remain below $3.16\times10^{-4}$ through $T=24$. The eight-site off-critical pump also reaches $T=24$ with the same $8.90\times10^{-4}$ peak, accumulated during the early transient. Its cumulative evolution time is 190 seconds, including both documented cold restarts; independent scoring takes another 11 seconds. [Pump trajectories and costs](pump.md)

![Measured cost of completed trajectories at fixed global error targets](figures/matched_cost.png)

Each point selects the cheapest **measured** completed candidate at the indicated target, model, size and horizon. Controls may differ between points. Missing points indicate that the archive contains no qualifying path; they do not prove impossibility. Curves do not establish an asymptotic complexity exponent. Small systems may saturate their entire physical tangent space.

The historical method remains faster on several already successful paths. For example, the older eight-site off-critical pump reached the $10^{-3}$ target in 22.3 seconds including its online reference gate; the new independently scored path takes 125.8 seconds of evolution through $T=8$. The new method's removal of oracle feedback and its unified controls are useful, but they have not produced a universal speedup. Historical comparisons explicitly include their online-check cost. [Matched old/new costs](results/accuracy_targets.csv)

## Matched-accuracy ablations and the minimal useful components

The ablation tables select completed paths at common global targets after varying local tolerances. They retain misses and incomplete runs. They test numerical components rather than comparing equal local tolerance and assuming equal trajectory accuracy.

| Component | Measured evidence | Practical decision |
|---|---|---|
| Accurate force beyond the trajectory requirement | Ring: tightening relative solve tolerance from $10^{-5}$ to $10^{-7}$ raises matrix actions from 1,145 to 1,539 with no useful benefit for a $10^{-3}$ target. Eight directions at $10^{-4}$ use 976 actions and still pass. | Use the shortest correction validated at the global target. |
| Pump current-root predictor | All four tested predictor-disabled four-site critical paths stop before $t=.62$ within their budgets; predictor-enabled paths reach eight. | Retain this physical predictor. Previous-force warm starts alone are insufficient here. |
| Product/counter metrics and warm starts | Ring identity/cold variants pass but need 1,756/1,582 actions versus 1,145. Pump product weighting shows no robust advantage. S120 identity weighting also passes the strict small-chain target with a deeper solve. | Keep cheap beneficial metrics model-specific; do not require a universal preconditioner. |
| Strict intermediate compression gate | Ring strict adaptive runs grow rank and spend their budget while already overresolving the target. Fixed-cap32 critical N14 and absorbing N16 paths meet $10^{-3}$. | Retain adaptive allocation as an option; use fixed ceilings where validated. |
| Persistent witness/global positivity certificate | All new paths use positive opening plus conditional probes and independent signed scoring. Probe-disabled benign small cases have unchanged trajectories. | Remove persistent witness solves from this route; retain inexpensive conditional probes as diagnostics. |
| Repeated first-stage force solve | Ring fresh calls fall 256→198; pump small-case trajectories are identical with about 23% fewer fresh calls; S120 N8 still passes $10^{-3}$ with 640 versus 707 matrix actions. | Enable endpoint reuse after checking the target; retained as an explicit option. |
| Full intermediate S120 source and repeated norm sweeps | Direct contractions agree to roundoff; the optimized off-critical eight-site path preserves its error and action count. | Remove both from the default S120 route. |
| Integrator order | S120 N4 Heun passes $10^{-3}$ in 1.78 s, fixed-bond BS3(2) in 1.82 s, and the explicit non-Lawson variant in 5.94 s at retuned local tolerances. BS3(2) uses fewer steps in the pump comparison. | Keep one primary BS3(2) driver and a small Heun ablation; choose by measured target cost. |

[Ring matched ablations](results/ring_ablations.csv) · [Pump matched candidates](results/pump_matched.csv) · [S120 ablations](spin.md)

These results identify a small working core: a physical positive opening, a gauge-fixed projected equation, a sufficiently accurate short force correction, Hermitian root compression, time-error control, and enough tensor capacity. Optional metrics, predictors and linear transport must justify their cost through the model's trajectory. Local sign probes help detect some failures; they do not guarantee the canonical branch globally. There is no claim that one tested component set is mathematically minimal for arbitrary dynamics.

## Representation cost versus evolution overhead

For the critical 12-site pump at $t=1$, a rank-16 root has a single-cut error floor $2.31\times10^{-3}$, so it cannot meet $10^{-3}$. With onsite gain, a constructive rank-16 approximation at the same size and time has error at most $8.75\times10^{-5}$; at 64 sites the bound is $2.55\times10^{-4}$. Larger off-critical evolution still exhausts its work budget. This exposes an algorithmic cost beyond the instantaneous spatial representation. [Pump reference-compression data](results/pump_representation.csv)

For original S120 at eight sites, the worst transient state of the bond-eight trajectory has an exact-root single-cut floor $1.26\times10^{-3}$ and attainable rank-eight error $2.22\times10^{-3}$. Its evolved error is $2.31\times10^{-3}$. Increasing accuracy there requires more tensor capacity, not just more Krylov iterations or smaller time steps. [S120 representation diagnostics](results/spin/representation.json)

![Attempted T=8 configurations, with incomplete prefixes distinguished](figures/all_attempts.png)

Larger coherent-model stress tests remain incomplete or have global error intervals too wide to establish a pass. The tested original pump does not yet show controlled long-time scaling beyond the small successful chains. At S120 N8 with ceiling twelve, 396 of 452 stages in the short-solve trial missed the requested projected residual; its median residual was $2.53\times10^{-3}$ against a $10^{-5}$ request. This is a failure of that force budget, distinct from the measured ceiling-eight representation floor. Increasing the Krylov budget to 36 directions and enabling endpoint-force reuse completes the same physical horizon in 65.9 seconds with peak $9.81\times10^{-4}$; only one of 171 fresh force evaluations exceeds the requested residual, slightly, at $1.23\times10^{-5}$. Paying for sufficient force accuracy avoids the rejected-step cascade. This follow-up changes two numerical controls; it does not isolate their separate timing effects. The scalar arithmetic scaling, direct contractions and bounded Krylov storage give polynomial work at fixed tensor ranks; the experiments do not establish that the required ranks, force resolution and accepted/rejected step counts remain manageable at fixed global error. Improving that remaining transient evolution is more consequential than adding stronger certificates or fitting a Markov-length law.

## Verification and archive

The archive contains **182 runs: 136 completed horizons and 46 stopped prefixes**, including the explicitly recorded continuation experiments. All accepted endpoints are independently scored. Model audits also rescore 199 saved roots or snapshots (66 ring, 35 pump, 98 S120).

The final full repository regression passed **525 tests and four executable benchmark checks**. The new package contributes **27 focused tests**, also run independently.

The focused tests compare projected forces to independent dense equations, direct source contractions to materialization, SVD distances to actual normalized root distances, and branch probes to deliberately sign-reversed roots. Driver tests cover relative residuals across scales, rollback, time-before-bond rejection, exact checkpoint clocks, cold continuation and optional endpoint-force reuse. The independent model audits rescore saved physical roots and reconcile accepted chronology, peaks and continuation provenance.

[Full regression output](results/regression.txt) · [Focused tests](results/focused_tests.txt) · [Environment](results/environment.json) · [Previous archive integrity](results/previous_manifests.json) · [New archive checksums](results/SHA256SUMS)
