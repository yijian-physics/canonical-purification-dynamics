# Canonical purification dynamics

[**Critical Ising chain under X and Z dephasing**](ising_cp/README.md) reproduces the canonical-root measurements through 256 sites. [Projected Sylvester solver](ising_cp/docs/algorithm.md) · [Theory and finite-size bounds](ising_cp/docs/physics.md) · [Reference data](ising_cp/reference/)

[**CMI loss and tensor complexity**](transition_tdvp/cmi_loss_complexity/REPORT.md) compares 576 interior probes, connected evolutions and controlled changes of basis. It separates the best possible local action from fitting error and the cost of ranked S-II-P.

[**Adaptive local unitary lift**](transition_tdvp/adaptive_local_lift/REPORT.md) reaches the 1% target through both early bath layers on chains up to 65 spins. The comparison with ranked S-II-P separates gate support, fitting information and accumulated error through the interacting crossing.

[**Rank-controlled spatial S-II-P**](transition_tdvp/rank_controlled_siip/REPORT.md) passes 15 of 22 larger transfer rows at the 1% signed-root target. The study separates physical rank growth, compression error and projected solver cost, with full interacting crossings verified through nine sites.

[**Scaling spatial S-II-P at fixed signed-root accuracy**](transition_tdvp/scaling_adaptive_siip/REPORT.md) adds two 16-site ring passes, compares paired time and memory costs, and checks interacting motion through nine spins with independent early-time bounds through 65.

[**Adaptive spatial S-II-P across four families**](transition_tdvp/adaptive_spatial_siip/REPORT.md) passes the 1% signed-root test through nine interacting spins and 65 spins at zero coupling. The study also runs six direct transfers, full-MPO bridge probes, and a separate compatibility suite.

[**Spatial MPO S-II-P at 17, 33 and 65 spins**](transition_tdvp/dynamical_markov/CROSSING.md) reaches the 1% signed-root target through the $V=0$ crossing. At 65 spins the standard run uses bond four and peaks at 0.052% error.

[**Dynamical Markov-length crossing**](transition_tdvp/dynamical_markov/REPORT.md) compares fitted local unitary lifts with S-II-P at 1% signed root error. The study follows product-state dynamics, tests the same bridge channel before and at the crossing, and repeats the SWSSB, S120 and pump benchmarks.

The [S-II-P benchmarks across small and large CMI losses](transition_tdvp/loss_siip/REPORT.md) compare a shared projected solver with local unitary lifts on SWSSB, S120 and the fermion pump. They include distant-pair tests, signed trajectories to time 8, timings and solver failures.

**[Local unitary lifts and per-channel CMI loss](transition_tdvp/cmi_loss_lift/REPORT.md)** · [Research note (PDF)](transition_tdvp/cmi_loss_lift/local-unitary-lifts.pdf) · [Code, data and editable source](transition_tdvp/cmi_loss_lift/README.md)

A local lift can stay accurate even when the Markov length diverges. In the SWSSB ring, three preparations have very different conditional mutual information (CMI) but nearly identical losses and polar-lift errors. The study also tests the zero-onsite-gain fermion pump and distinguishes the short-time response of polarized S120 spins from a separate dimer preparation.

The [SWSSB lifts without a global parity record](transition_tdvp/swssb_unconditioned/REPORT.md) test how ordinary Markov length affects the required window. Through time 1 the plane rotation needed the entire ring for the original ensemble. A local polar fit needed 4–6 sites. Both struggled when a clock erased a distant correlation. The study includes [one-clock error bounds](transition_tdvp/swssb_unconditioned/bounds.md), [Markov-length proofs](transition_tdvp/swssb_unconditioned/theory.md) and uncharged MPS runs through 64 sites.

The [local Gaussian lifts of the fermion pump](transition_tdvp/local_lift_comparison/pump_gaussian.md) reach 1% global signed-root accuracy through time 8 on 256 sites with onsite gain. The same ranges miss without gain. The study also includes a capped MPS replay and a separate paired-site preparation sweep.

The [parity-conditioned SWSSB lift](transition_tdvp/swssb_conditional/REPORT.md) tests directional recovery windows, conditional information loss, and signed-root accuracy from 8 to 256 sites against optimal supported gates and S-II-P.

[**Local unitary lift versus optimized S-II-P**](transition_tdvp/local_lift_comparison/REPORT.md) compares global signed-root accuracy through time 8 on the SWSSB ring, fermion pump and S120, including windows, bond caps and observer-free cost at a common 1% target.

[**Consolidated physical-site S-II-P**](transition_tdvp/compact_siip/REPORT.md) measures signed-root trajectories through time 8 in the original and detuned models, including the 64-site gain pump. It compares force guesses, contractions and positive rank openings at a common 1% target.

[**General S-II-P for off-critical chains**](transition_tdvp/general_offcritical/REPORT.md) evaluates a shared projected Sylvester solver on SWSSB, the vacuum fermion pump and dephased S120, plus a finite-range Liouvillian MPO on hundreds of sites.

[**Fermion pump at fixed global signed-root accuracy**](transition_tdvp/pump_scaling/REPORT.md) extends the original 32-site physical-root trajectory through time 128, separates reference-root rank from numerical overhead, and retains the unresolved 64-site failure.

[**Unified adaptive S-II-P: simpler numerical controls and matched-accuracy benchmarks**](transition_tdvp/unified_siip/REPORT.md) introduces a common projected solver and time/bond controller, faster S120 contractions, conditional sign checks, and explicit accuracy frontiers across critical and off-critical models.

[**Off-critical S-II-P scaling tests**](transition_tdvp/offcritical_siip/REPORT.md) compare two absorbing and one active SWSSB rate, a pump with its dark orbital lifted, and S120 with independent onsite dephasing. They separate the bond required for a global signed-root target from the cost of reaching it along the numerical trajectory.

[**Scalable physical-site S-II-P with signed-root error control**](transition_tdvp/scalable_siip/REPORT.md) measures the bond required by the canonical root separately from error accumulated by the evolution. It includes a guarded command for the SWSSB ring, fermion pump and S120 spin chain, with verified startup intervals at 64 sites and long-time accuracy and failure cases.

[**Optimized S-PCG and S-II-P on all three transition models**](transition_tdvp/optimized_comparison/REPORT.md) compares ambient and tangent-space force solves on connected trajectories, with signed path errors, measured work, rank-opening controls and separate certification results.

The [physical-site TDVP study from the vacuum](transition_tdvp/vacuum_spatial_tdvp/REPORT.md) evolves the fermion pump and the S120 spin chain from time zero, treats the initial rank opening separately, and measures signed-root error through the transient and at long times on chains up to 32 sites.

**[Long-time fermion pump and S120 spin dynamics](transition_tdvp/coherent_long_time/REPORT.md)** includes loadable spatial roots, signed-error bounds on 4,096 sites, and physical-site Galerkin TDVP continuations through time 32. The report gives successful sizes and opening times alongside the early-time cases that exceeded the error target.

[**Root-only TDVP across three transition models**](transition_tdvp/README.md) compares the repository’s preconditioned Method A with Davidson-inspired linear force and witness solves and a tangent-projected Sylvester solver. The [rank-opening derivation](transition_tdvp/rank_opening.md) shows when the witness distinguishes the signs of a newly occupied mode. The experiments measure error in the canonical root, its square and the conditional mutual information.

**[Factor versus positive-witness scaling study](factor_tdvp_accelerated/scaling_report.md)** —
recovered Actions experiments, repeated comparisons at matched global error,
separate witness/force/physical-reference costs, and explicit resource limits.
At three and four spins and global error at most 1e-7, factor MPO-LSQR is
22.7 and 29.3 times slower than root plus witness in the measured configurations.
This is an implementation-specific result, not a universal scaling law.
[Original matrix-free force study](factor_tdvp_accelerated/report.md) ·
[Reproduce](factor_tdvp_accelerated/README.md) · [Continue this work](HANDOFF.md)

## New: direct factor-TDVP and benchmark comparison (November 2026)

| Research note | Read on GitHub | Typeset PDF |
|---|---|---|
| Factor-TDVP mathematics and implementation | [Mathematical note](factor_tdvp/report.md) | [Download PDF](factor_tdvp/factor_tdvp_note.pdf) |
| Cross-algorithm benchmarks | [Comparison report](factor_tdvp_comparison/report.md) | [Download PDF](factor_tdvp_comparison/comparison_report.pdf) |

- **[Factor-TDVP mathematical note and implementation](factor_tdvp/report.md)** — positive canonical-root factorization $`X=HH^\dagger`$, real-linear MPO tangent dynamics, rank-opening bridges, tests, and limitations.
- **[Cross-algorithm benchmark report](factor_tdvp_comparison/report.md)** — matched comparisons against root TDVP, positive-witness correction, practical local-unitary fitting, and half-Petz, including measured global errors, failure cases, and scaling bottlenecks.
- **[Reproduce the new experiments](factor_tdvp_comparison/README.md)** — tests, benchmark commands, tables, and plots. The earlier [overview of the methods](two_ways_to_evolve_canonical_purification.md) remains available.

**Current status:** The factor representation enforces positivity of its reconstructed root, but the finite-size solver has not shown a speed or scalability advantage over existing methods. The comparison retains accuracy failures and distinguishes global errors from local diagnostics and certificate bounds.

Research implementations for evolving the canonical purification of a mixed spin state under local noise.

The current scope assumes a specified path of physical channels whose steps are locally reversible on the states encountered. The two approaches are tensor TDVP with explicit rank-opening treatment and finite local lifts on buffered physical and reference sites. The new half-Petz implementation constructs the latter directly from physical marginals and the channel.

Read [the original algorithm note](two_ways_to_evolve_canonical_purification.md) for the assumptions, algorithms and earlier evidence. The [new benchmark comparison](factor_tdvp_comparison/report.md) now tests several shared physical examples, though a generic matched-accuracy scaling result remains open.

**Latest comparison.** On a tilted-noise benchmark, fitting a three-site unitary gives about **289 times lower global CP error** than a three-site half-Petz update at tilt 0.1. A five-site active window restores numerical precision for both. The accuracy difference persists through 256 spins. The unitary fit uses five-site physical data, and half-Petz uses its active window. These are single-update results. [Comparison report and figure](tilted_half_petz_comparison/report.md)

**TDVP at 512 spins.** A positive MPO witness and an independent density-residual check bounded the global CP error by $`2.97\times10^{-6}`$ on a correlated mixed chain under uniform dephasing. On an exactly solvable noncommuting parity ensemble at the same size, the measured CP error was $`2.32\times10^{-7}`$. The full-rank extension and its scaling limits are described in the [witness study](scalable_cp_witness/report.md).

## Implementations

| Directory or entry point | Content |
|---|---|
| [cp_tdvp](cp_tdvp/report.md) | MPS tensor TDVP, square-root-time integration, dense and single-excitation force backends |
| [scalable_cp_witness](scalable_cp_witness/report.md) | Two-site TDVP, positive-factor correction, global CP bounds and a long-range parity benchmark through 512 spins |
| [factor_tdvp](factor_tdvp/report.md) | Recovered finite-size factor-MPO TDVP implementation with support audits |
| [factor_tdvp_accelerated](factor_tdvp_accelerated/scaling_report.md) | Matrix-free MPO-LSQR force, repeated four-method scaling comparisons, retained raw measurements and resource failures |
| [factor_tdvp_comparison](factor_tdvp_comparison/report.md) | Executed comparisons of factor/root TDVP, witness correction, local-unitary fitting and half-Petz, with timings and failure diagnostics |
| [tilted_half_petz_comparison](tilted_half_petz_comparison/report.md) | Half-Petz versus local-data fitting and the exact-target unitary optimum, through 256 spins |
| [half_petz_evolution](half_petz_evolution/report.md) | Explicit half-Petz MPS evolution, local Kraus-factor caches and global CP-error benchmarks through 256 spins |
| [local_cp_large](local_cp_large/report.md) | Finite doubled-site unitary fitting from physical marginals, MPS application and local error checks |
| [automatic_rank_opening](automatic_rank_opening/report.md) | Support leakage detection, finite positive startup and guarded continuation |
| [cluster_dephasing.py](cluster_dephasing.py) | Exact cluster-state benchmark with bounded CP bond dimension |
| [cp_branch_methods.py](cp_branch_methods.py) | Cluster gate-support, angle-scaling and tensor-search controls |
| [kraus_tdvp_handoff](kraus_tdvp_handoff/report.md) | Historical four- and six-spin handoff experiment and force-solver controls |
| [cat_buffer_counterexample](cat_buffer_counterexample/report.md) | Regression for the restricted reference-compression update on GHZ dephasing |

Each implementation folder carries its Python dependencies from this project so its scripts can be run directly. Recorded CSV results and selected state tensors accompany the reports. Python 3.11 was used for the recorded runs.

## Reproduce

From the repository root, install the pinned numerical dependencies and run the checks.

```sh
python -m pip install -r requirements.txt
python cluster_dephasing.py --outdir run_outputs/cluster
python cp_tdvp/validate_tdvp.py --outdir run_outputs/tdvp-validation
python cp_tdvp/cp_tdvp_evolution.py --part clock --outdir run_outputs/clock
python half_petz_evolution/validate_half_petz_evolution.py
python half_petz_evolution/test_half_petz_evolution.py --n 6 64 256 --out run_outputs/half-petz
python local_cp_large/local_cp_large.py --help
python cat_buffer_counterexample/cat_buffer_counterexample.py
```

The individual reports provide the larger benchmark commands. Some runs require substantially more time or memory than the validation commands. Compare global vector errors, physical marginal errors and doubled-site marginal errors using the definitions in each report.

## Recorded results and corrections

The reports retain the experimental settings and numerical limitations of their studies. Generic Ising and single-excitation stress tests exercise numerical components, and the explicit cluster recovery supplies a benchmark within the local reversibility promise. A recovery radius for each generic stress-test trajectory remains to be established.

The restricted reference-compression Kraus update in the historical handoff study has a different optimization domain from a general unitary on doubled sites. Its GHZ failure concerns a step outside the local reversibility promise.

The uploaded handoff implementation includes the sweep-cache correction described in the cat regression. The recorded handoff tables were generated before that correction. Rechecks of the four-spin ten-step buffer-two, six-spin ten-step buffer-two, and six-spin 32-step buffer-three Kraus controls preserve their reported CP errors at the quoted precision. Other recorded rows remain historical measurements.

The recorded large-chain quantum CP checks compare finite-window doubled marginals. The classical Ising test additionally supplies an exterior-CMI bound. A generic efficient global CP certificate and a generic thermodynamic-limit implementation remain research targets.


## Explicit half-Petz evolution

The new engine applies the supported half-Petz forward map directly to MPS tensors. Local physical factors evolve with the known onsite channels independently of the numerical CP. The local factors are compressed by SVD to preserve small populations at the root scale. The update uses the active window alone and performs no variational unitary solve or post-update branch correction.

Starting from pure cluster and non-Clifford controlled-phase states, 20 sweeps to t=1 with a three-site window and bond four give global CP errors of 3.00e-13 and 5.40e-13 at 256 spins. Analytic MPS references enter only when scoring the runs. The report includes undersized-window and bond controls, cutoff and time-step checks, and the inverse-conditioning error at very small startup times. Generic onsite qubit Kraus maps are supported by the interface. The large-chain accuracy measurements cover the two explicitly locally reversible families described in the report.
