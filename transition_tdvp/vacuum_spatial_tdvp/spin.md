# S120 physical-site TDVP from the polarized vacuum

The connected spatial solver starts with the normalized product root at time zero in the spin-$X$ eigenbasis. It opens rank during a single interval of length $2^{-10}$ by default. Every later stage constructs $\mathcal L(X^2)$ from the current numerical paired-site MPO and solves in its two-site MPS variation space. On the matched bond-4 runs the signed error peaked during the initial growth of rank and generally fell toward a size-dependent stationary bias. The comparison with a block-product manifold isolates the consequences of prohibiting physical entanglement across selected spatial cuts. [Connected trajectories](results/spin/connected_scaling.csv) · [Spatial block comparisons](results/spin/block_scaling.csv) · [Model, including boundary jumps](https://arxiv.org/abs/2610.18983)

## Separate opening from the vacuum

Use the two end jumps $X_1,X_N$ and the interior jumps $J_j=X_j+X_{j+1}$, at the rate in S120. The physical Kraus column on the vacuum for counts $m_j$ is

$$
v_m=\frac{h^{|m|/2}}{\sqrt{\prod_j m_j!}} e^{-h\sum_jJ_j^2/2}\prod_jJ_j^{m_j}|0\rangle.
$$

The jumps commute and $\sum J_j^2=2NI+2\sum_j X_jX_{j+1}$. Expand the second exponential after removing the scalar $e^{-Nh}$, retaining $|m|+2l\le k$ for its power $l$. Each retained vector is supported on strings with at most $k$ physical flips. A sparse excitation list gives the columns of $V$. Use the positive root $U\Sigma U^\dagger$ from the SVD $V=U\Sigma W^\dagger$. The sparse paired-site TT-SVD returns an MPO, then Hermitian rounding and normalization give the actual entrance state. The retained excitation subspace grows as $\sum_{i\le k}\binom{N}{i}$. The opening itself has polynomial cost in $N$ at fixed $k$ and can dominate runtime as $k$ increases. The expansion order, opening trace and TT truncation loss are recorded. Both Kraus truncation and TT truncation can affect the signed error. This initial computation includes jumps across **every** internal bond of the connected chain. It is used once. [Sparse Kraus opening and smooth force](spin_native.py)

## Connected physical matrices at every smooth stage

Let $B$ be the repository's gauge-fixed two-site Hermitian variation frame. The implementation computes

$$
(B^* \mathcal S_X B + \delta I)v=B^*\mathcal L(X^2),\qquad \mathcal S_X(V)=XV+VX .
$$

It contracts the uncompressed source onto the frame, applies the operator by physical-site tensor contractions, uses warm-start MINRES, subtracts the radial component and rounds the force to its working bond. The shift $\delta$ is the configured value divided by $\sqrt{2^N}$. The driver archives the residual of the original, unshifted equation at each stage. Shifting, early Krylov termination and rank restrictions introduce independent errors. Hermitian rounding projects onto the real Pauli-coordinate manifold. It preserves Hermiticity at retraction. Signed scoring and the small-system negative-part checks quantify its effect on the principal branch. These connected trajectories do not carry an unconditional positivity certificate. [All stage journals and actual numerical roots](results/spin/connected) · [Small-system sign measurements](results/spin/connected_sign.csv)

We use $s=\sqrt t$ so $dX/ds=2sF(X)$ has a regular leading contribution when the first root amplitudes grow as $\sqrt t$. Split $F(X)=\mathcal L X+G(X)$. The local Schur multiplier $e^{h\mathcal L}$ handles the linear action **on the root** between evaluations of $G(X)$. The tests use two-stage integrating-factor midpoint and a four-stage Lawson Runge–Kutta variant, with a Hermitian MPS retraction at every stage. Repeated truncations may reduce formal integration order. The long-step control computes the distance of the current root to its own jump-basis diagonal and increases the permitted step when this distance becomes small. It continues to evaluate projected forces through the requested time. The baseline applies Hermitian bond truncation and normalization alone. The balanced variant adds the conserved-diagonal retraction described below. Both integrate all smooth stages from their current numerical roots. The scalar observables of a run are computed after its trajectory has finished. [Integrator and run configurations](spin_native_runs.py)

| Sites, bond 4 | Peak sampled signed error | Error at $t=0.125$ | Error at $t=8$ |
|---:|---:|---:|---:|
| 2 | 0.002077 | 0.001853 | 0.000143 |
| 3 | 0.003937 | 0.002000 | 0.000078 |
| 4 | 0.005669 | 0.002986 | 0.000079 |
| 5 | 0.007487 | 0.004210 | 0.000218 |
| 6 | 0.009337 | 0.005538 | 0.000403 |
| 8 | 0.011781 | 0.008382 | 0.000799 |
| 10 | 0.013290 | 0.010894 | 0.001279 |

All peaks in this table occur at $t=1/256$, the first scored point after the opening. The mesh, maximum Krylov count, shift, cap and opening order are matched. The table measures selected checkpoint errors and leaves the times between them unscored. For the coarser 12-site production mesh, a separate physical symmetry decomposition gives signed errors 0.01976, 0.01383, 0.00613 and 0.00413 at times $1/64$, $1/8$, $1/2$ and 8. General-purpose reference intervals were much wider in the first half unit of time. [Independent 12-site reference](results/observer_connected_tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2.csv)

At four sites, changing to RK4, tightening the linear solve, halving the time mesh and admitting all 16 central spatial Schmidt sectors reduced the maximum sampled error to $1.59\times10^{-5}$. The same refined mesh at cap 8 gave $4.21\times10^{-4}$. Reducing the entrance interval fourfold at cap 8 gave essentially the same peak. At six and eight sites modest increases in bond or smaller shifts sometimes failed to improve the peak; the released grid includes unstable or inaccurate completed cases.

## Long times and the conserved physical diagonal

The unbiased jump-basis diagonal of the vacuum density is $2^{-N}$ at every site configuration. Each S120 jump is diagonal in that basis, so the physical equation preserves all these entries. The late-time connected TDVP states approached the stationary manifold while retaining an error in this conserved diagonal. From the vacuum to $t=32$, the matched eight-site bond-4 run took 257 smooth midpoint steps and retained signed error $7.98\times10^{-4}$. With the current-root step rule, a 16-site cap-4 run and a 32-site cap-3 run both took 51 smooth steps and retained signed errors around 0.00746 and 0.12819, respectively. At $t=0.125$ a separate five-site fidelity bound places the signed errors of the 16-, 24- and 32-site tested roots above 0.00635, 0.08720 and 0.08712. These are fixed finite numerical configurations. [Independent larger-size bounds](results/observer_connected_intervals.csv)

For matched runs on 6, 12, 16 and 32 sites, we added a local-tensor contraction and a constrained retraction after the usual smooth update. Define $E=2^N\operatorname{diag}(XX^\dagger)-I$, implemented by contracting the column physical leg of each root tensor with its conjugate and propagating only the row-diagonal leg. Take $W=I-\alpha E$ and propose the Hermitian normalized MPO obtained by rounding $W X W$. In exact arithmetic this congruence preserves positive semidefiniteness whenever the input is positive semidefinite. Subsequent TT cuts need separate sign checks. Each trial uses a fixed $\alpha=1/4$ or $1/8$ and is accepted only if it reduces $\|E\|_F/\sqrt{2^N}$ by at least one percent. At most two corrections are made per smooth step. The opening is unchanged. This update uses only the conserved diagonal specified by the initial state and the current candidate. The code never supplies an equilibrium root. [Balancing retraction](spin_balance.py)

At six sites the signed peak changed from 0.009336 to 0.009333, while the $t=8$ endpoint fell from $4.03\times10^{-4}$ to $1.92\times10^{-13}$. At 12 sites the $t=2$ error was bracketed between $1.394\times10^{-5}$ and $1.502\times10^{-5}$. At $t=8$ it was below $6.79\times10^{-14}$ in the floating-point reference interval; the original endpoint was 0.004128. These late results are at contraction precision. The independent 12-site symmetry scorer found an early signed distance of 0.01955 at $t=1/64$ and 0.01313 at $t=1/8$. It measured $1.4841\times10^{-5}$ at $t=2$ and $2.45\times10^{-14}$ at $t=8$. The retraction addresses the invariant responsible for the late bias while leaving an appreciable transient error. [Matched balanced 12-site direct scores](results/observer_connected_tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2_2_24_0_1.csv)

The same retraction was tested at $N=16$ (bond 4) and $N=32$ (bond 3) with exactly the baseline opening, plateau trigger and numerical mesh. All four matched paths took 51 smooth TDVP steps through $t=32$. The balanced trajectories accepted 39 and 30 diagonal corrections, respectively, through $t=8$ and then needed none at later steps. The large early-time lower bounds come from physical local fidelities. The terminal upper estimates are at binary64 contraction precision. [All matched conservation checkpoints](results/conserved_diagonal.csv) · [Independent spatial reference intervals](results/observer_connected_intervals.csv)

| Sites | Balanced signed lower at $t=1/8$ | Balanced signed upper at $t=8$ | Balanced signed upper at $t=32$ | Baseline signed distance at $t=32$ |
|---:|---:|---:|---:|---:|
| 16 | 0.004936 | $9.79\times10^{-14}$ | $2.34\times10^{-15}$ | 0.007463 |
| 32 | 0.08803 | $1.41\times10^{-13}$ | $3.75\times10^{-15}$ | 0.12819 |

## An exactly reducible spatial Galerkin control

Fix every $b$-th physical MPO bond at dimension one and saturate internal physical bonds within each contiguous block. The resulting spatial manifold has roots $X=\bigotimes_c X_c$ with unit block Frobenius norm. Write $\rho_c=X_c^2$. A physical dephasing jump $A+B$ crossing a cut contributes an additional $-[A,\rho_c]\otimes[B,\rho_{c+1}]$ beyond its two separate local dissipators. Its overlap with any one-block root variation vanishes because $\operatorname{Tr} X_c[A,X_c^2]=0$. Consequently if each block solves the local Sylvester force for the corresponding cut interval, including the two end channels, the global root derivative $\sum_c F_c\otimes X_{\ne c}$ satisfies the Galerkin equation for *all* variations of the prescribed manifold. Local terms remain coupled throughout each block. No additional spatial variation exists across a rank-one bond on this manifold. The dense matrices in this solver have dimension at most $2^b$, and equal blocks share their numerical trajectory. The single-block $b=N$ control has exponential cost in system size. The global physical MPO retains its explicit cut ranks. [Solver](spin.py)

The entrance uses the reduced channel on each initially pure physical block and takes its positive root at the short opening time. Assembling their product already omits cross-cut correlations during the entrance. The costs of these missing coherences are included in the global error. At later times we solve the current block Sylvester equations in the block's numerical eigenbasis at every Lawson RK stage. The positive retraction, removed null source, normalization changes and contractive *block* density-defect ledger are recorded. The latter ledger controls the effective block equation. The separate global score includes missing physics across all selected cuts. [Block root arrays, step counts and numerical bounds](results/spin)

For a scalable lower bound, select disjoint pairs straddling different cuts, with at least one traced spin between pairs and no shared numerical block. S120's reduced physical state on those pairs is a tensor product. In the jump basis the trace sets each outside difference to zero, splitting the finite-channel kernel. The numerical marginal also factors between these pairs and within each chosen pair across the imposed cut. If their individual root fidelities are $f_i=\|\sqrt{\rho_i}\sqrt{\sigma_i}\|_1$, fidelity monotonicity gives the signed-root distance lower bound $\sqrt{2(1-\prod_i f_i)}$ for positive unit roots. The reported values include a numerical slack and allowance for block normalization error. At late times, comparison with identity and a normalized-trace moment bound bracket the signed distance on both sides. Block distances to identity are evaluated using the squared differences of their entries before combining products, to avoid loss of precision. The interval arithmetic involving the stored block tensors uses floating point. [Scoring implementation](spin_runs.py)

At fixed block width 4 and $t=0.125$, measured global signed errors on 6, 8 and 10 sites were 0.1466, 0.1518 and 0.2113. The cut-fidelity lower bound at 16, 64, 128 and 512 sites was 0.1588, 0.3146, 0.4394 and 0.8170 respectively, rounded down. At 512 sites, the $t=8$ error was bracketed near $1.522\times10^{-6}$. With fixed width and any selected pair fidelity uniformly below one, the lower bound tends to $\sqrt 2$ as the number of independent pairs increases. This demonstrates the cost of the imposed rank-one cuts. The full-block eight-site control instead gave a peak of $1.70\times10^{-5}$; the same code evaluates the unrestricted full block at the cost of diagonalizing a 256-dimensional physical root four times per step. [All 1,237 block comparisons](results/spin/block_scaling.csv)

## Reproduction

The connected archive contains 37 trajectories, 463 scored roots, 3,915 accepted smooth steps, 9,896 force stages and 347 independent small-chain negative-part checks. The four matched 16- and 32-site continuations can be replayed from vacuum with `python3 -m transition_tdvp.vacuum_spatial_tdvp.conservation --replay`. Omitting `--replay` audits the saved tensors. [Archive verification](results/spin/verification.json) · [Conservation replay driver](conservation.py)

Run these modules from the repository root with NumPy, SciPy and pytest available. The block files store the *numerical* individual root matrices and times. Calling `spin_runs.load(n, block, t)` reassembles their physical paired-site MPS. The connected NPZs hold the actual local tensors at every scored time, indexed by checkpoint and site. The archive helper `spin_audit.load_connected(path, t)` returns an MPS.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.vacuum_spatial_tdvp
python3 -m "$m.spin_runs"
python3 -m "$m.spin_runs" --width 4 6 --mesh .5
python3 -m "$m.spin_runs" --width 4 6 --mesh 2
python3 -m "$m.spin_runs" --width 4 6 --opening .000244140625
python3 -m "$m.spin_runs" --score
for group in grid small controls rk4 refined large long balanced
do
    python3 -m "$m.spin_native_runs" "$group" --workers 2
done
python3 -m "$m.conservation" --replay
python3 -m "$m.spin_native_runs" aggregate
python3 -m "$m.spin_audit"
python3 -m pytest -q transition_tdvp/vacuum_spatial_tdvp/spin_test.py
~~~
