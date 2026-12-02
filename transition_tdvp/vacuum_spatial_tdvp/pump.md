# Physical-site TDVP from the vacuum for the open fermion pump

The state advanced by the integrator is a normalized Hermitian operator $X$ stored as a paired-site MPS. The first stored root is the exact vacuum at $t=0$. A separate short physical jump expansion opens rank at $h_0=0.001$ in the main runs. Every following smooth step updates the incoming spatial tensors. The generator is the unit-rate Lindbladian with creation jumps $c_i^\dagger+c_{i+1}^\dagger$ on the open chain. The independent physical reference is first read after the numerical trajectory has ended. [Integrator](pump_spatial.py) · [Exact contraction of the projected physical source](pump_projected.py) · [Offline scoring](observers.py)

## Positive-branch rank opening

Let $G=J^\dagger J$ be the one-particle Gram matrix of the specified jumps. Form the positive matrix $T=\sqrt{h_0G}(I+h_0G/4)$ once, in the **physical site basis**. Define the completely positive map $\mathcal J_T(A)=\sum_{ij}T_{ij}c_i^\dagger A c_j$. Starting at $V=|0\rangle\langle0|$, the opening builds and Frobenius-normalizes

$$
X_{\rm open}\propto \sum_{p=0}^{N-1}\frac{1}{p!}\mathcal J_T^p(V).
$$

The uncompressed sum is positive in every newly occupied particle sector. In the Gram eigenbasis its sector weights are the exterior products of the eigenvalues of $T$. The exact empty-to-occupied root amplitude ratio for a jump rate $\lambda$ would be $\sqrt{\exp(h_0\lambda)-1}$. Retaining the first two terms of its expansion gives the stated $T$, with per-orbital error of order $(h_0\lambda)^{5/2}$. The rank of $G$ is $N-1$, so the dark orbital remains unoccupied in this exact-arithmetic opening. Its implementation compresses each gain term and partial sum in the physical MPS. This can perturb positivity and dark support. Small-chain signed comparisons and archive audits measure its effect. This treatment selects the branch explicitly at the sole physical opening, then leaves evolution to the spatial force. The fourth-order Runge–Kutta stages themselves perform no fresh preparation.

## Current-root force and two-site Galerkin correction

Let $C_{ij}=\mathrm{Tr}(X c_i^\dagger c_j X)$ and $S_{ij}=\mathrm{Tr}(X c_i^\dagger X c_j)$. These are temporary equal-time Jordan–Wigner contractions on the current, normalized numerical root. The real pump and its preparation give real symmetric matrices. A matrix $K$ is determined on the bright one-particle subspace by

$$
CK+KC=(SG+GS)/2,\qquad Kd=0
$$

for the known dark orbital $d_j=(-1)^j/\sqrt N$. The real symmetric site matrix gives a root-velocity proposal

$$
D_K(X)=\sum_{ij}K_{ij}(c_i^\dagger X c_j-c_i X c_j^\dagger).
$$

On the ideal Gaussian orbit this lift solves the full Sylvester equation. To see this, in a common eigenbasis let $a,b$ be the nonnegative empty and filled amplitudes of one bright mode. Then $C=b^2$, $S=ab$, $K=\lambda a/(2b)$. The proposed derivative of the two amplitudes is $(-Kb,Ka)$, which differentiates their squares with the prescribed gain rate. The construction uses this identity only to derive a force from the current spatial state. Its contractions use no future time, analytic occupations, or retained covariance trajectory. The [force test](pump_test.py) compares the lifted derivative with the many-body Lindblad source and independently checks the full projected equation on a non-Gaussian root.

At a compressed root the Gaussian identity can fail. For the primary Galerkin solver, let $B$ be the existing real, Hermitian, gauge-fixed two-site MPS variation frame at that root. Starting from $v_0=B^*D_K(X)$, apply bounded MINRES to

$$
(B^*\mathcal S_X B)\delta v
 = B^*\mathcal L(X^2)-(B^*\mathcal S_XB)v_0.
$$

The direct-source arm contracts $B^*(\mathcal L\circ L_X)(X)$, where $L_X(Y)=XY$. This uses the spatial cores of $X$ twice and the fixed-bond physical Lindblad MPO. Its only generator compression removes structural singular values below relative $10^{-14}$ in binary64. A four-site arbitrary positive-root regression compares it to the explicitly evaluated full source. Three- and six-site numerical checks also agreed within $3\times10^{-15}$ relative error. The initial root and generator, contraction work and iteration budgets determine the trajectory. We report the recomputed before/after relative projected residuals. In later runs the additional velocity-cut and radial-removal allowance is recorded as well. The returned force is a finite-iteration approximation, and an attained time alone gives no accuracy guarantee.

The update uses fourth-order Runge–Kutta in $s=\sqrt t$, with the chain rule $\partial_s X=2s\,\partial_t X$. Each stage constructs a normalized, Hermitian, fixed-bond spatial approximation. A bound $\Delta s\le0.22s$ resolves the vicinity of the opening. A separate trust control limits $\|\delta v\|$ to a fraction of $\|v_0\|$. It reduces amplification of nearly null Sylvester directions at late times. Some trials use a fixed maximum physical $\Delta t$. The scalar residual can be large relative to a nearly vanishing late-time source. Signed global checkpoints are independently scored in every arm.

Two controls retain the same physical-site evolution and time integrator. The compressed-source control cuts the temporary square and the applied generator to twice the state bond before projecting. The lift-only control sets the MINRES budget to zero and advances $P_XD_K(X)$. It is a spatial TDVP for a Gaussian velocity extension, whose off-orbit continuation can differ from the original projected Sylvester equation. The `arm` column distinguishes all three. The streamed implementation batches the Jordan–Wigner moment contractions and directly encodes the two-site projection of the raising-minus-lowering map. Dense small-chain comparisons check its equivalence to explicitly contracting the MPO. [Cases and costs](results/pump/summary.csv) · [Checkpoints and single-cut lower floors](results/pump/checkpoints.csv)

At fixed bond, the feedback contractions, the bright-site Sylvester solve and both spatial projector sweeps cost polynomial work in $N$. The bright-space solve uses matrices of size $N-1$. The signed-reference tier is separate. It uses dense Slater sectors through nine sites and an independently constructed Schmidt MPO with a cut-error bracket at larger sizes.

## Measured scaling

On four sites at the full spatial bond 16, the sampled peak signed errors through $T=16$ were $4.33\times10^{-4}$, $6.92\times10^{-5}$ and $1.36\times10^{-5}$ at $\Delta s=0.15,0.09,0.045$, respectively, with 12 correction iterations available. Their common early relative-step limit makes the last two meshes coincide close to the opening. The finest-mesh endpoint error was $1.33\times10^{-7}$. At six sites, bond 24 and six correction iterations reached $T=16$ with peak $2.54\times10^{-4}$ and endpoint $1.23\times10^{-4}$. Bond 16 with 12 iterations gave peak $1.03\times10^{-2}$ at the same horizon. The runs change both bond and solver budget. They show increased iterations alone could not compensate for the smaller spatial bond.

The long-time stress at four sites used the same vacuum opening, bond 16, eight iterations and $\Delta s=0.09$. The unguarded run had signed error $3.44\times10^{-8}$ at $t=32$ and $0.868$ at $t=64$. Limiting the update of the Krylov correction to one quarter of the predictor norm yielded endpoint error $2.58\times10^{-8}$, with sampled peak $6.92\times10^{-5}$. Setting a maximum physical step of 0.4 without the trust limit also yielded sampled peak $6.92\times10^{-5}$, ending at $7.83\times10^{-8}$. These two actual Galerkin controls isolate a late instability occurring well after the initial transient.

At fixed bond, the signed errors grow rapidly through the transient. The checkpoint table includes both independent reference errors and the exact-root single-cut lower floor at the same bond, evaluated using real-arithmetic Schmidt identities in binary64. Full-matrix Slater-sector scoring of all 15 archived 12-site pump snapshots independently checked their spatial reference brackets. For example, at $t=16$ the original bond-eight, six-iteration root has dense signed error 0.265199292. [Independent 12-site scores](results/observer_pump_dense12.csv)

A lower floor rules out a target at that cap. A larger measured error also includes trajectory history, force resolution, integration and retraction. All pump lengths refer to the open chain and physical time units of the original generator. The sampled peak is the largest score on the saved observation grid. Relative residuals, finite-size errors and finite computation budgets do not by themselves locate a thermodynamic transition.

On the common bond-eight, six-iteration grid each completed run takes 60 fourth-order steps from the opening through time 16. The table gives the upper endpoint of the independently scored signed distance. For 10 sites and larger, the last column includes the two endpoints explicitly.

| Sites | Opening at 0.001 | $t=0.1$ | $t=1$ | $t=8$ | $t=16$ |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.0000800 | 0.00394 | 0.0227 | 0.0354 | 0.04374 |
| 6 | 0.000274 | 0.00719 | 0.0485 | 0.1121 | 0.14764 |
| 8 | 0.000433 | 0.00924 | 0.0614 | 0.1595 | 0.20578 |
| 10 | 0.000575 | 0.01119 | 0.0690 | 0.1863 | [0.23974195, 0.23974197] |
| 12 | 0.000842 | 0.01262 | 0.0749 | 0.2085 | [0.2651990, 0.2651996] |
| 16 | 0.00118 | 0.01561 | 0.0845 | 0.2206 | [0.2762989, 0.2763055] |
| 24 | 0.00177 | 0.02022 | 0.0995 | 0.2407 | [0.3043818, 0.3045220] |
| 32 | 0.00224 | 0.02276 | 0.1116 | 0.2498 | [0.3199772, 0.3203349] |

At the diffusion-scale time $T=N^2=36$, six sites at bond 24, two MINRES iterations and a trust radius of 0.1 reached an endpoint and sampled peak of $8.22\times10^{-4}$ in 65 steps. At eight sites, bond 8 with trust radius 0.25 reached $T=N^2=64$ but had error 0.307. With the finer bond 20 and two iterations the run reached its 220 s ceiling after the $t=32$ observation. At twelve sites, the bond-eight $T=64$ run had upper error 0.401. These retain the same physical-site state throughout. Some larger-bond attempts exhausted their time budget during the early transient. All reported work ceilings refer to evolution, and independent scoring is timed separately.

An additional every-step replay at four sites through $T=64$ scores all 106 actual accepted RK4 steps plus the vacuum and opening. The trusted peak is $8.09\times10^{-5}$ at $t=0.4624$. The unguarded replay first exceeds $10^{-3}$ at $t=59.7043$ and ends with error 0.868. [Every-step signed comparisons](results/pump/every_step.csv)

![Physical pump root accuracy versus time, size and late-time stabilization](results/pump/physical_pump_scaling.png)

### Dark support as a failure diagnostic

For the fixed dark orbital $d$, $Q=d^\dagger d$ is an orthogonal projector and $QX_*=0$ for the true canonical root. Consequently $\|X-X_*\|_F\ge\|QX\|_F=\sqrt{\mathrm{Tr}(QX^2)}$. This lower bound requires only a contraction of the actual numerical root. At $t=16$, the bond-eight roots on 16, 24 and 32 sites had dark occupation 0.07139, 0.08406 and 0.08827. The associated signed-error lower bounds were 0.267, 0.290 and 0.297, compared with observed upper endpoints 0.2764, 0.3046 and 0.3204. By comparison the necessary single-cut bond floors were 0.02651, 0.04370 and 0.04611 respectively. The numerical branch therefore lost substantial occupied-support accuracy during its evolution. [Archive audits](results/pump/archive_audit.csv)

A matched retraction applies the physical empty-dark projector $P=I-d^\dagger d$ on both sides of the opening and each accepted spatial step. The two compressed MPO products use work bond $2\chi$, followed by Hermitian normalization at the original cap. The same projected force and Runge–Kutta stage formulas are used throughout. The stored state can again leak from the exact dark support when rounded. This is measured directly.

| Sites | Signed error upper at $t=16$, original | With support retraction | Measured post-round dark occupation |
|---:|---:|---:|---:|
| 8 | 0.20578 | 0.04856 | $1.205\times10^{-5}$ |
| 16 | 0.27631 | 0.07849 | $3.027\times10^{-5}$ |
| 24 | 0.30453 | 0.13914 | $7.033\times10^{-5}$ |
| 32 | 0.32034 | 0.18371 | $1.016\times10^{-4}$ |

These runs used the same six MINRES iterations, bond 8, time grid and vacuum opening formula. The improvement after restoring the known support confirms that dark leakage was consequential. Signed errors remain above the single-cut floors after support correction. At 32 sites the independently scored endpoint intervals were $[0.3199772,0.3203349]$ before this retraction and $[0.1833440,0.1837017]$ with it. The latter trial's largest sampled upper bound was 0.197414. Its 60 steps took 49.7 s, offline scoring took 10.2 s, and the worker reached 181.5 MiB resident memory. The original run took 194.3 s with other sweeps active. The measurements do not isolate the retraction's computational overhead. [32-site retraction receipt](results/pump/n32_chi8_k6_ds0.09_open0.001_t16_exact_dark_stream.json)

### A common prescription at the diffusion scale

A separate size series fixes bond 8, two physical Galerkin corrections, trust fraction 0.1, the spatial dark-support retraction, and $\Delta s=0.18$. All four chains reached $T=N^2$. The table gives the independently observed signed Frobenius error, accepted RK4 steps and evolution time. Each endpoint was the largest error on its sampled observation grid. The endpoint reference intervals at 16, 24 and 32 sites have widths below $3.4\times10^{-11}$.

| Sites | $t=0.1$ | $t=1$ | $t=16$ | $T=N^2$ | Error at $T$ | Dark occupation at $T$ | Steps | Evolution (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.01160 | 0.06394 | 0.05538 | 64 | 0.466110 | $2.71\times10^{-9}$ | 64 | 10.2 |
| 16 | 0.01973 | 0.09430 | 0.07609 | 256 | 0.700632 | $2.11\times10^{-4}$ | 110 | 42.9 |
| 24 | 0.02401 | 0.11011 | 0.13903 | 576 | 1.288326 | $9.64\times10^{-6}$ | 154 | 90.7 |
| 32 | 0.02734 | 0.12598 | 0.17662 | 1024 | 1.426422 | $1.45\times10^{-2}$ | 198 | 150.0 |

At eight sites the dense endpoint negative-part norm is 0.44102 and the global signed error is 0.46611. Replacing each eigenvalue of the numerical root by its absolute value leaves a root error of 0.46601. The squared-density error $\|X^2-X_*^2\|_F$ is 0.21735. The near-zero dark occupation and the absolute-root comparison together show substantial error within the allowed support that survives sign correction. The absolute-root and density comparisons are offline diagnostics. [Archive audits](results/pump/archive_audit.csv)

The square-root-time mesh permits physical steps of order $2N\Delta s$ near this endpoint. The fastest bright mode of the analytic trajectory has empty amplitude decaying at rate $\lambda_{\max}/2$. By $s=N$, the full nominal step in that linear decay can exceed the real-axis stability interval of RK4. This observation and the four-site fixed-step ablation motivate treating late-time growth separately from the bond-limited early transient. The finite-bond projected evolution has additional errors, so this scalar stability argument alone does not identify their relative contributions.

The complete study contains 62 trajectories, including 43 direct-source Galerkin trials, 8 compressed-source trials and 11 lift-only controls. Fourteen trials exhausted their evolution wall budget. There are 921 signed scores on the observation grids and 216 additional scores in the two every-step replays. Thirty-five reconstructable checkpoint archives supply 160 saved spatial roots. The source cutoffs, trust controls and iteration ceilings are recorded per case.

## Run and inspect

Use the repository root and a single BLAS thread per worker. The `--exact` flag selects the direct contraction of the projected source. `--stream` applies the same projector contractions without forming the complete lifted-velocity tensor product MPO. Case JSONs include the full parameters, initial and opening rows, individual physical checkpoint scores, accepted step counts, wall time and any censor. The score grid is made of requested observation times. When a configured wall limit is reached, the last fully stored observation is reported. Resident-set size includes the independent observer. The standalone archive audit independently checks normalization, Hermiticity, and dark occupation of saved tensors, and measures the spectrum and signed distance at small size. The real-arithmetic Gram/Schmidt reference intervals and their numerical contractions use binary64.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.vacuum_spatial_tdvp
python3 -m "$m.pump_runs" 4 16 8 --exact --stop 64 --trust .25
python3 -m "$m.pump_runs" 6 24 6 --exact --budget 240
python3 -m "$m.pump_runs" 24 8 6 --exact --stream --budget 320
python3 -m "$m.pump_runs" 32 8 6 --exact --stream --dark-retract --budget 360
python3 -m "$m.pump_step_audit"
python3 -m "$m.pump_summary"
python3 -m "$m.pump_figures"
python3 -m "$m.pump_audit"
python3 -m pytest -q transition_tdvp/vacuum_spatial_tdvp/pump_test.py
~~~
