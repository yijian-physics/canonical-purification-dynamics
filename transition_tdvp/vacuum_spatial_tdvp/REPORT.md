# Physical-site TDVP from the vacuum

Both the open fermion pump and the S120 spin interval were evolved from their polarized product vacuum by a connected physical-site MPS algorithm. A positive rank-opening step handles the initial square-root singularity. Each subsequent accepted step evaluates a tangent force on the incoming numerical root. The pump reaches 32 sites at fixed time 16 and is also tested on its size-dependent relaxation time. The spin chain reaches 32 sites at time 32. The accuracy of these trajectories depends strongly on the part of the path being measured.

![Signed Frobenius distance to the principal root against physical time and against system size for matched, connected TDVP trajectories](results/vacuum_connected_scaling.png)

**Reading the figure.** The top panels follow trajectories from the opening. The lower panels compare sizes at identical physical times, solver settings and bond caps. Plotted values are direct distances or the upper end of a signed-reference interval. Shading spans the interval and is often narrower than the line. The pump panel uses the unguarded bond-eight series and S120 uses the unbalanced bond-four series. Each table below identifies the further changes used to improve these baselines. [Plotted measurements](results/matched_connected.csv) · [Plotting script](overview.py)

## What is advanced

Write $X=\sqrt{\rho}$ for the exact target. The numerical object is a normalized, Hermitian paired-site tensor train with one tensor per physical site. Its working density is always $X^2$. At a smooth stage, let $B$ span the allowed gauge-fixed variations of one or two neighboring physical tensors and $\mathcal S_X(V)=XV+VX$. The spatial solvers use the Galerkin equation

$$
(B^\dagger\mathcal S_X B)v=B^\dagger\mathcal L(X^2),\qquad F=Bv .
$$

The root update uses $F$ in $s=\sqrt t$ and retracts the resulting finite step to the spatial bond cap. The tests use finite MINRES budgets. Residuals before and after correction, physical-site compression, shifts, and changes of the state during retraction affect the measured accuracy.

- **Pump.** The open-chain generator has unit-rate jumps $c_j^\dagger+c_{j+1}^\dagger$. Jordan–Wigner contractions of the current root supply a Gaussian velocity proposal. The headline runs refine its projected velocity with MINRES using the full physical source contracted onto $B$. Moments are recomputed from the current tensors at each stage. Two tested safeguards limit the correction relative to the proposal and project onto the known empty-dark-orbital support before rounding. [Derivation and settings](pump.md)
- **S120.** The calculation uses the paper's interval geometry with interior jumps $\sigma_j^x+\sigma_{j+1}^x$ and a single-site $\sigma^x$ jump at each end. Its integrating factor applies the known linear dephasing map to root-stage combinations. A projected solve supplies the nonlinear remainder. An optional constrained retraction computes the defect in the conserved diagonal of $X^2$ and applies a Hermitian congruence when it reduces that defect. All steps, including the late large steps, evaluate the physical tangent force. [Derivation and settings](spin.md) · [Physical model and boundary terms](https://arxiv.org/html/2610.18983v1#A10)

## Why the opening is separate

If $P$ projects onto the occupied range of $X_0$ and $Q=I-P$, then $Q\mathcal S_{X_0}(F)Q=0$ for every finite $F$. At the vacuum the physical source has $Q\mathcal L(X_0^2)Q\succeq0$ with nonzero trace. Its trace is $2(N-1)$ in this pump geometry and $2N$ for S120. Smooth TDVP alone therefore misses the leading occupied amplitude of order $\sqrt h$. The pump opening builds positive number-sector weights from a finite physical gain expansion at $h=0.001$. The spin opening takes the positive root of a short physical Kraus expansion at $h=1/1024$. Spatial rounding can perturb either opening and is included in its score.

An old witness supported on the vacuum assigns the same overlap to opposite signs in the new subspace. A positive witness with weight on that subspace can help distinguish the signs. Here the positive branch is supplied by the opening construction. It is checked against the signed principal root after the fact. In an eight-site diagnostic, reversing newly populated spectral signs at $h=1/1024$ changes the signed root by 0.2331 for the pump and 0.2487 for S120 while the corresponding squares agree within $2\times10^{-15}$. The minimum possible relative residual of the *smooth* initial equation is 0.412 and 0.382 respectively. [Opening data](results/opening_audit.csv) · [Diagnostic code](opening_audit.py)

## Pump size and time dependence

The matched runs below use bond 8, six MINRES iterations per stage and the same $\Delta s$ rule. The support correction column changes only the dark-sector retraction, with an algebraically equivalent streamed contraction where needed. Distances are rounded. The finite-width reference intervals are retained in the linked data.

| Sites | Baseline at 0.1 | At 1 | At 8 | At 16 | With empty-dark retraction at 16 |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.00394 | 0.0227 | 0.0354 | 0.04374 | — |
| 6 | 0.00719 | 0.0485 | 0.1121 | 0.14764 | — |
| 8 | 0.00924 | 0.0614 | 0.1595 | 0.20578 | 0.04855 |
| 10 | 0.01119 | 0.0690 | 0.1863 | 0.23974 | — |
| 12 | 0.01262 | 0.0749 | 0.2085 | 0.26520 | — |
| 16 | 0.01561 | 0.0845 | 0.2206 | 0.27630 | 0.07848 |
| 24 | 0.02022 | 0.0995 | 0.2407 | 0.30438–0.30453 | 0.13899–0.13914 |
| 32 | 0.02276 | 0.1116 | 0.2498 | 0.31997–0.32034 | 0.18334–0.18371 |

At 32 sites and time 16 the exact-root Schmidt spectrum alone imposes a signed-error floor of 0.0461 at bond 8. The unguarded trajectory also placed about 0.0883 probability in the forbidden dark orbital, giving an independent signed lower bound of about 0.297. The support correction reduces the probability to 0.000102. Its remaining error considerably exceeds the Schmidt floor. At time 1 the same correction actually increases the 32-site error from approximately 0.112 to 0.123. [Per-time data](results/pump/checkpoints.csv) · [Support and sign measurements](results/pump/archive_audit.csv) · [Single-cut floors](results/rank_floors.csv)

Small-chain accuracy can be much higher. At four sites and full central bond 16 a trusted correction kept the signed error below $8.10\times10^{-5}$ at every accepted step through $t=64$, ending at $2.58\times10^{-8}$. Removing the trust limit on the matched run gave an endpoint error of 0.868. At six sites and bond 24, four correction iterations with a trust limit of 0.25 reached $t=36$ with sampled peak $2.51\times10^{-4}$ and endpoint $1.26\times10^{-4}$. [Every-step scores](results/pump/every_step.csv) · [Exact case configurations and measured costs](results/pump/summary.csv)

### The pump at its diffusion time

The slowest bright decay rate is of order $N^{-2}$. A common physical time such as 16 probes a progressively earlier fraction of that relaxation as the chain grows. We therefore ran a second matched series all the way to $T=N^2$, using bond 8, two MINRES iterations, $\Delta s\le0.18$, a 0.1 correction trust limit and the empty-dark retraction. Each trajectory starts again at the vacuum. The differences from the six-iteration fixed-time prescription prevent attributing differences *between* those two series to time alone.

| Sites | $T=N^2$ | Signed error at $T$ | Numerical root on the bright-filled state | Exact root on that state |
|---:|---:|---:|---:|---:|
| 8 | 64 | 0.46611 | 0.89132 | 0.99997 |
| 16 | 256 | 0.70063 | 0.75666 | 0.99997 |
| 24 | 576 | 1.28833 | 0.17012 | 0.99997 |
| 32 | 1024 | 1.42642 | −0.01736 | 0.99997 |

Here the bright-filled state contains all $N-1$ bright fermions and leaves the dark orbital empty. At 32 sites its signed expectation has the wrong sign. At 16 sites the state with an additional hole in the slowest bright orbital also has a wrong-sign expectation, $-0.2854$ versus $+0.00731$. A second calculation using only the two dominant physical states bounds the reference tail by $7.23\times10^{-9}$ throughout this table. At eight sites a full-matrix check reproduces the signed distance and finds a negative-part norm of 0.4410. The low-bond scheme therefore fails along the physical relaxation trajectory even after enforcing its known conserved support. [Independent terminal checks](results/pump_terminal.csv) · [Offline sector contractions](pump_terminal.py)

## S120 size and time dependence

The matched bond-four series has its largest sampled error at $t=1/256$, the first observation after the opening. Smaller steps and more spatial freedom reduced the four-site sampled peak from 0.00567 to $1.59\times10^{-5}$. The larger series below keeps the cap, shift, solver budget and original mesh fixed.

| Sites | Error at 1/256 | Error at 1/8 | Error at 8 |
|---:|---:|---:|---:|
| 2 | 0.00208 | 0.00185 | 0.000143 |
| 4 | 0.00567 | 0.00299 | 0.000079 |
| 6 | 0.00934 | 0.00554 | 0.000403 |
| 8 | 0.01178 | 0.00838 | 0.000799 |
| 10 | 0.01329 | 0.01089 | 0.001279 |

The longer runs below use a coarser matched mesh for each corrected/uncorrected pair. The conserved observable is the jump-basis diagonal $\operatorname{diag}(X^2)=2^{-N}\mathbf1$. The correction uses the vacuum's diagonal and the evolving numerical root. The 16- and 32-site balanced runs each took 51 smooth steps through time 32. All bounds and small terminal values are in binary64.

| Sites, bond | Balanced error at 1/8 | Balanced error at 2 | Late time | Original late error | Balanced late error |
|---|---:|---:|---:|---:|---:|
| 12, 4 | 0.01313 | 0.00001484 | 8 | 0.004128 | $2.45\times10^{-14}$ direct |
| 16, 4 | $\ge 0.00493$ | $[1.57,1.72]\times10^{-5}$ | 32 | 0.00746 | $\le 2.34\times10^{-15}$ |
| 32, 3 | $\ge 0.08803$ | $[2.2629902,2.2629935]\times10^{-4}$ | 32 | 0.12819 | $\le 3.75\times10^{-15}$ |

The five-site fidelity bound proves an early failure at 32 sites for any global signed tolerance below 0.088. The late bound reflects both the invariant correction and the loss of physical coherences as the spin chain relaxes. An endpoint-only benchmark would miss this transient. The comparison from 16 to 32 sites also changes the cap. [Conservation time series and costs](results/conserved_diagonal.csv) · [Independent connected-chain scores](results/observer_connected_intervals.csv) · [12-site direct comparison](results/observer_connected_tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2_2_24_0_1.csv)

## Error measurement and interpretation

The distance is $E(t)=\|X_{\rm stored}(t)-\sqrt{\rho_{\rm exact}(t)}\|_F$. Reversing signs can leave $X^2$ unchanged, so a density comparison or an optimized global sign would answer a different question. For short chains we compare full matrices. At larger sizes the pump observer constructs an independent Slater reference with a truncation radius. S120 uses a combination of a finite-channel polynomial reference, reduced-state fidelity lower bounds, and direct symmetry-block scores where feasible. Intervals include mathematical reference truncation estimates evaluated in binary64. They are offline validation and have no directed-roundoff guarantee. A sampled peak covers only its specified grid. [Observer definitions and validation](observers.md) · [Benchmark protocol](protocol.md)

The pump paper derives a divergent thermodynamic Markov length at fixed positive time. For S120 the paper establishes the initial CMI response and leaves a fixed-positive-time algebraic tail open. These finite-chain tests measure signed-root error. They show when rank opening, spatial compression, sign drift and invariant violation matter. A causal contribution from a divergent Markov length, or a critical exponent for this solver, remains undetermined. [Physical results and scope of S120](https://arxiv.org/html/2610.18983v1#A10)

## Reproduction and scope

Use the repository root with Python, NumPy and SciPy. Pin BLAS to one thread for comparable wall budgets. The model reports include exact stepper and audit commands. The finite dense ambient controls and the fixed-block spin control have different variational spaces or costs from the two connected headline solvers. [Pump commands](pump.md) · [Spin commands](spin.md) · [Finite-chain control grids](control.md) · [Independent scoring commands](observers.md)

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.vacuum_spatial_tdvp
python3 -m "$m.pump_runs" 32 8 6 --ds .09 --stop 16 --budget 360 --exact --stream --dark-retract
python3 -m "$m.pump_runs" 32 8 2 --ds .18 --stop 1024 --budget 480 --exact --trust .1 --stream --dark-retract
python3 -m "$m.conservation" --replay
python3 -m "$m.overview"
python3 -m "$m.verify"
~~~

The verification receipt covers 62 pump attempts (48 completed and 14 time-censored), 37 connected S120 trajectories, 67 dense finite-chain controls and 1,237 block-product size/time scores. Pump attempts include 43 direct-source Galerkin, eight compressed-source Galerkin and eleven predictor-only controls. All finite-size conclusions above identify their solver. This follow-up builds on the branch's existing [Method A and alternatives](../README.md). [Integrated verification](results/verification.json) · [Regression output](results/regression.txt) · [Execution environment](results/provenance.json) · [Artifact checksums](results/SHA256SUMS)

| Objective | Outcome |
|---|---|
| Evolve both connected spatial roots from the original vacuum | Completed with one separately recorded opening per trajectory, including the 32-site runs. |
| Resolve signed error as size and time grow | Measured directly at smaller size and bounded independently at larger size. The largest S120 transient has a one-sided lower bound. |
| Improve long-time accuracy | S120 diagonal balancing removed measured stationary drift. Empty-dark support improved the pump at fixed time 16. The tested fixed-bond pump scheme still failed at diffusion times. |
| Establish a large-size pathwise tolerance or isolate critical scaling | Open. These data include explicit threshold violations and do not yield a thermodynamic exponent. |
