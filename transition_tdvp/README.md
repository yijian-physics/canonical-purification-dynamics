# Does canonical-purification TDVP fail near a transition?

[**CMI loss and tensor complexity**](cmi_loss_complexity/REPORT.md) compares 576 interior probes, connected evolutions and controlled changes of basis. It separates the best possible local action from fitting error and the cost of ranked S-II-P.

[**Adaptive local unitary lift**](adaptive_local_lift/REPORT.md) reaches the 1% target through both early bath layers on chains up to 65 spins. The comparison with ranked S-II-P separates gate support, fitting information and accumulated error through the interacting crossing.

[**Rank-controlled spatial S-II-P**](rank_controlled_siip/REPORT.md) passes 15 of 22 larger transfer rows at the 1% signed-root target. The study separates physical rank growth, compression error and projected solver cost, with full interacting crossings verified through nine sites.

[**Scaling spatial S-II-P at fixed signed-root accuracy**](scaling_adaptive_siip/REPORT.md) adds two 16-site ring passes, compares paired time and memory costs, and checks interacting motion through nine spins with independent early-time bounds through 65.

The [S-II-P benchmarks across small and large CMI losses](loss_siip/REPORT.md) compare a shared projected solver with local unitary lifts on SWSSB, S120 and the fermion pump. They include distant-pair tests, signed trajectories to time 8, timings and solver failures.

The [per-channel CMI loss study](cmi_loss_lift/REPORT.md) asks when a short unitary can update a state with long-range conditional correlations. It compares the ideal lift bound with measured gate and trajectory errors for SWSSB, the fermion pump and S120. [Research note (PDF)](cmi_loss_lift/local-unitary-lifts.pdf) · [Code and data](cmi_loss_lift/README.md)

The [parity-conditioned SWSSB lift](swssb_conditional/REPORT.md) tests directional recovery windows, conditional information loss, and signed-root accuracy from 8 to 256 sites against optimal supported gates and S-II-P.

[**Local unitary lift versus optimized S-II-P**](local_lift_comparison/REPORT.md) compares global signed-root accuracy through time 8 on the SWSSB ring, fermion pump and S120, including windows, bond caps and observer-free cost at a common 1% target.

[**Consolidated physical-site S-II-P**](compact_siip/REPORT.md) measures signed-root trajectories through time 8 in the original and detuned models, including the 64-site gain pump. It compares force guesses, contractions and positive rank openings at a common 1% target.

[**General S-II-P for off-critical chains**](general_offcritical/REPORT.md) evaluates a shared projected Sylvester solver on SWSSB, the vacuum fermion pump and dephased S120, plus a finite-range Liouvillian MPO on hundreds of sites.

[**Fermion pump at fixed global signed-root accuracy**](pump_scaling/REPORT.md) extends the original 32-site physical-root trajectory through time 128, separates reference-root rank from numerical overhead, and retains the unresolved 64-site failure.

[**Unified adaptive S-II-P: simpler numerical controls and matched-accuracy benchmarks**](unified_siip/REPORT.md) introduces a common projected solver and time/bond controller, faster S120 contractions, conditional sign checks, and explicit accuracy frontiers across critical and off-critical models.

[**Off-critical S-II-P scaling tests**](offcritical_siip/REPORT.md) compare two absorbing and one active SWSSB rate, a pump with its dark orbital lifted, and S120 with independent onsite dephasing. They separate the bond required for a global signed-root target from the cost of reaching it along the numerical trajectory.

[**Scalable physical-site S-II-P with signed-root error control**](scalable_siip/REPORT.md) measures the bond required by the canonical root separately from error accumulated by the evolution. It includes a guarded command for the SWSSB ring, fermion pump and S120 spin chain, with verified startup intervals at 64 sites and long-time accuracy and failure cases.

[**Optimized S-PCG and S-II-P on all three transition models**](optimized_comparison/REPORT.md) compares ambient and tangent-space force solves on connected trajectories, with signed path errors, measured work, rank-opening controls and separate certification results.

The [physical-site TDVP study from the vacuum](vacuum_spatial_tdvp/REPORT.md) evolves the fermion pump and the S120 spin chain from time zero, treats the initial rank opening separately, and measures signed-root error through the transient and at long times on chains up to 32 sites.

The [long-time fermion pump and S120 study](coherent_long_time/REPORT.md) tests spatial canonical roots at fixed physical time and on the pump diffusion scale, with explicit error bounds and measured limits on the early-time spin evolution.

[Matched S-PCG and projected-Galerkin transition study, finite-size tests and tensor-network results](spcg_galerkin_scaling/REPORT.md)


The [adaptive stabilization study](adaptive_stabilized/REPORT.md) measures signed-root error with occupied-support truncation, a persistent positive witness and adaptive time stepping. It compares strict density-assisted certification with root-only accuracy and extends the SWSSB bond and information measurements through twelve sites. [Endpoint and path bond thresholds](adaptive_stabilized/results/scan/bonds.csv) · [General-method accuracy and failures](adaptive_stabilized/results/root_endpoints.csv)

The [exact-solver and active-witness study](exact_solver_comparison/REPORT.md) calls the original PCG-plus-polar baseline below **A0**. On matched inputs, an accurate force amplified SWSSB parity leakage, while an underconverged force caused the large S120 root error. The study also measures how much a root-only witness repair and a separately propagated physical-density corrector each change the result. [Final errors for 215 trajectories](exact_solver_comparison/results/endpoints.csv)

On a six-spin SWSSB ring at the reported critical rate, Algorithm I lost the odd-parity sector at bond dimension four. Its final root was positive to roundoff but occupied the wrong sector. Doubling the bond brought all three methods to a root error of $2.39\times10^{-5}$. The same low-bond method also failed well inside the active phase. In the coherent fermion pump all three methods tracked the four-site root after the initial rank opening. In the S120 spin model an underconverged tangent solve produced a large root error while the CMI error stayed below $5.1\times10^{-6}$ nats at the endpoint. These finite-chain tests identify numerical failure mechanisms. They do not locate a universal threshold in Markov length.

| Method | Smooth root update | Witness |
|---|---|---|
| A, original TDVP | Use the repository’s one-site marginal-product preconditioner and restarted PCG on the ambient force equation. Project the force, take a two-site midpoint step, and apply the polar retraction. | Construct an event-local factor for branch selection. |
| I, Davidson-inspired TDVP | Solve the linear Sylvester equation by expanding a search space with diagonal-preconditioned residuals. Take a two-site midpoint step with the refined force. | Apply the same linear solver to the Newton increment of the factor at fixed $X$. |
| II, tangent-projected TDVP | Project the Sylvester operator and source onto a gauge-fixed two-site MPS tangent frame. Run unpreconditioned LSMR, then take the midpoint step. | Project the witness equation onto its factor tangent frame and solve it with unpreconditioned LSMR. |

Each stage obtains its physical state from $\rho=X^2$. The benchmarks score the stored Hermitian root with $\|X-\sqrt{\rho_{\rm ref}}\|_F$. Comparing the CMI of $X^2$ alone loses the signs of the eigenvalues of $X$. The positivity diagnostic $\|X-HH^\dagger\|_F$ bounds the negative-part norm $\|X_-\|_F$. The benchmarks measure both quantities. [Equations and Method A review](algorithms.md) · [Reproduction commands](reproduce.md)

![Measured SWSSB representation floors and trajectory errors, and coherent-model root errors and reference CMI](results/transition_comparison.png)

## Rank openings throughout the evolution

At the start and trial midpoint of each interval, the driver checks whether the generator populates the kernel of the current root. Given a candidate, it verifies the finite-channel rank change from the accepted incoming root. A confirmed opening uses that channel applied to the incoming $X^2$. The channel output is temporary. A benchmark can therefore start at the pure input or change generators later without carrying a physical-density trajectory. The generic support checks and channel action are dense finite-chain calculations. The projected force and witness solves on smooth segments use polynomial-cost MPO contractions at fixed bonds. [Opening code](rank_opening.py) · [Smooth projected solver](projected.py)

**The witness helps when it has weight in the opening direction.** If $u$ has root magnitude $s>0$, changing its sign from positive to negative increases the squared distance to $HH^\dagger$ by $4s\|H^\dagger u\|^2$. The previous witness can assign both signs exactly the same distance. At an opening we seed its new support from the physical generator. In the three-site fermion test, three modes opened from vacuum. The seeded witness resolved two new signs. The third population entered at higher order, and the positive channel root fixed its sign. The code measures positivity again after truncating the root to its storage bond. [Derivation and degeneracies](rank_opening.md) · [Opening tests](tests/test_rank_opening.py)

## A. SWSSB on the odd-parity ring

We used the parity-preserving pair and triple channels with rates $1-\alpha$ and $\alpha$ per site. The paper estimates $\alpha_c\simeq0.44$ from defect-density scaling. We evolved a uniform odd-parity ensemble at each rate. A separate local-relaxation experiment started near each finite ring’s stationary distribution. The sparse classical generator supplies the independent reference. [Zhang, Eqs. (1)–(3)](https://arxiv.org/pdf/2605.29113) · [Generator and observables](swssb.py)

| Six spins, uniform odd input to $t=8$ | Bond | Step | A root error | I root error | II root error |
|---|---:|---:|---:|---:|---:|
| $\alpha=0.44$ | 4 | 0.20 | 0.05239 | **1.41421** | 0.07961 |
| $\alpha=0.44$ | 4 | 0.05 | 0.05264 | 0.05267 | 0.05279 |
| $\alpha=0.44$ | 8 | 0.20 | 0.00002393 | 0.00002393 | 0.00002393 |

In the first row, all of I’s retained smooth force solves met tolerance. By $t=6$ its even-parity weight was 1, the negative-part norm was 0.190, and the maximum CMI error across the measured buffers was 0.564 nats. The next confirmed opening, at $t=6.8$, acted on this already incorrect numerical sector. At $t=8$ the stored root was positive to roundoff, the even-parity weight was still 1, and the CMI error was 0.0787 nats. The exact evolution preserves odd parity. The endpoint witness distance of 1 was a loose positivity bound. At the same bond and step, I’s root error was 0.0291 at $\alpha=0.15$ and 1.4142 at $\alpha=0.80$. The coarse-run failure extends beyond the critical region. [Trajectories](results/swssb_relaxation.jsonl) · [Off-critical and step controls](results/swssb_relaxation_controls.jsonl)

The eight-spin local-relaxation test at $\alpha=0.44$, $t=0.5$ had root errors of 0.0760/0.0760/0.0744 for A/I/II at bond four. The Schmidt-tail lower bound for any root at that bond was 0.0646. At bond eight all three errors were 0.00626 and the bound was 0.00600. The 16-spin stationary bond-four bound was 0.1109 at $\alpha=0.44$ and 0.1201 at $\alpha=0.50$. In this ring geometry global parity also contributes to CMI. At $\alpha=1$ the uniform odd root has bond two and full-exterior CMI $\log 2$. [Eight-spin trajectories](results/swssb_size.jsonl) · [Stationary controls](results/swssb_stationary.csv)

## B. Main-text fermion pump and native spin realization

For the open-chain jumps $c_j^\dagger+c_{j+1}^\dagger$, the vacuum opens while a dark mode remains empty. The paper proves infinite Markov length in the infinite chain for every fixed finite $t>0$. We also tested its local spin realization in Eq. (4), initialized with a maximally mixed auxiliary qubit in each cell. [Negari, Zou and Hsieh, Sec. II](https://arxiv.org/pdf/2610.18983) · [Native spin implementation](auxiliary_spin.py)

At four fermion sites the kernel-block forcing at the vacuum has Frobenius norm 4. With opening disabled, all three methods missed the new support and had root error 0.10938 at $t=0.002$. Enabling the common bridge on the same four-interval grid gave 0.000813/0.000811/0.000811 for A/I/II. On a longer trajectory, one seed at 0.001 followed by 48 ordinary steps to 0.5 gave 0.001535 for each method at bond 16. No further bridge was accepted. The change from 24 to 48 steps reduced each error by a factor of about 4.5. [Startup controls](results/onset.jsonl) · [Continuous trajectories](results/continuous.jsonl)

In the native spin realization with three full cells (six qubits), bond 64 and two steps from 0.02 to 0.04, the errors were 0.001045/0.000997/0.000997. With four cells and bond four, the errors were 0.01569/0.01565/0.01710, above a representation floor of 0.01397. All four force stages in each four-cell run missed the requested tolerance. [Native spin data](results/auxiliary_spin.jsonl) · [Fermionic size sweep](results/coherent_size.jsonl)

## C. Eq. (S120) spin chain

For the commuting jumps $J_j=X_j+X_{j+1}$ we evolved the $Z$-polarized product input, including the two boundary channels of an infinite-chain interval. Eq. (S125) supplies an independent finite-interval reference. The paper derives an algebraic initial CMI susceptibility for S120. The fixed-positive-time divergence of its Markov length remains open. [Supplement, Sec. SX](https://arxiv.org/pdf/2610.18983#page=26) · [Reference CMI profiles](results/coherent_reference.csv)

| Four sites, bond 16, 48 steps from $t=0.001$ to $0.5$ | Force iteration cap | Force tolerance | Flagged stages / 96 | II final root error |
|---|---:|---:|---:|---:|
| First negative endpoint at $t=0.081615$ | 100 | $10^{-7}$ | 67 | **0.39973** |
| All sampled endpoints positive | 240 | $10^{-7}$ | 47 | 0.0014100 |
| All sampled endpoints positive | 800 | $10^{-9}$ | 17 | 0.0014013 |

At cap 100, Method II had endpoint negative-part norm 0.19987 and witness distance 0.64249, yet its maximum CMI error over measured buffer widths was only $5.03\times10^{-6}$ nats. A and I both had root error 0.0014013 on the same grid. Increasing II’s iteration budget recovered this accuracy. Bond 16 can represent every four-site operator in this control. [Stage and endpoint spectra](results/continuous_controls.jsonl) · [All three methods](results/continuous.jsonl)

## What the Davidson preconditioner changes

In matched four-step comparisons at force tolerance $10^{-7}$, preconditioning changed the iteration counts below. Each number sums the work across the interval. On four-site S120, both settings gave essentially the same midpoint root error, $4.19\times10^{-4}$. The earlier near-machine-precision result obtained using an independent density target does not apply to this root-only algorithm. [SWSSB controls](results/swssb.jsonl) · [Coherent controls](results/coherent.jsonl)

| Model | Force iterations, off → on | Witness iterations, off → on |
|---|---:|---:|
| Six-spin SWSSB, $\alpha=0.44$, bond 8 | 94 → 8 | 71 → 8 |
| Four-site S120, bond 16 | 475 → 96 | 246 → 104 |
| Four-site fermion, bond 16 | 82 → 92 | 106 → 145 |

The MPO implementation has 24 separate force-and-witness controls, including a range-preserving preconditioner for the singular pump. An eight-site directed-walker run used MPOs throughout smooth evolution at bond four. Its root error after one step of 0.25 was $3.36\times10^{-4}$ and its witness distance was $7.28\times10^{-10}$. A tight witness can certify proximity to the positive cone even when time discretization limits accuracy against the physical reference. [MPO algorithm and controls](mpo_davidson.md) · [Walker measurement](results/physical_mpo.json)
