# Open fermion pump

The stored variable is a normalized Hermitian root on the paired physical sites. The open chain has the unit-rate creation jumps $J_j=c_j^\dagger+c_{j+1}^\dagger$ for $1\le j<N$, starts in the physical vacuum, and has an empty staggered orbital. The reference scores use the signed global Frobenius distance. The implementation includes a physical two-site Galerkin integrator and a polynomial acceptance gate for its stored endpoints. [Production integrator](pump.py) · [Acceptance gate](pump_certificate.py) · [Physical model](https://arxiv.org/abs/2610.18983)

## Physical evolution

1. Diagonalize the single-particle jump Gram matrix $\Gamma$. The short gain channel on the vacuum has positive amplitudes $e^{-h\gamma_k/2}$ and $\sqrt{1-e^{-h\gamma_k}}$ in each jump orbital. Adjacent paired-site Givens gates rotate this one opening to physical sites. Summing local discarded singular-value norms and the final stored-root displacement bounds its signed error. The wall budget and certificate both include this step.
2. At each subsequent stage build an isometric real Hermitian two-site variation frame $B$ at the current numerical $X$. A two-sweep transfer contracts $b=B^*\mathcal L(X^2)$ with the finite-state physical generator and the two copies of $X$. A Krylov matvec contracts $Kz=2\operatorname{Re} B^*[X(Bz)]$ in Pauli coordinates. The default avoids building an ambient force, full normal matrix, or physical-basis vectors. The hybrid source option first attempts a bounded MPO product and accepts its projected source when the original Frobenius allowance meets the configured tolerance. Otherwise it evaluates the direct contraction. The stored-force residual relative to the exact projected source differs from the computed residual by at most this allowance in exact arithmetic. Structural roundoff of the generator is common to both paths.
3. Optionally contract the current root's two-point functions to obtain the inherited Gaussian velocity proposal and project it. For residual $r=b-Kv_0$, orthonormalize directions starting from $Kr$ and apply $K$ to generate a small working space $V$. Minimize $\|KV y-r\|^2+\lambda^2\|y\|^2$ in that space with optional ball $\|y\|\le\eta\|v_0\|$. A thin SVD of its few images and a scalar secular equation implement the trust constraint. Each correction lies in the range of $K$ in exact arithmetic. At convergence the zero-start undamped unrestricted solve fixes the Euclidean minimum-norm convention. An assisted correction inherits the null component of its proposal. Finite iteration count, damping, trust, radial removal and the work cut affect the delivered force. Receipts give the coordinate residual before radial removal and the independently recontracted residual after the radial projection and final Hermitian TT cut.
4. Use a physical-time-capped Runge–Kutta step in $s=\sqrt t$. Normalize and preserve Hermiticity at every stage. The standard endpoint retraction applies the empty-dark projector on both sides and rounds to the storage cap. The independent diagnostics measure the residual dark leakage after that cut. The only state entering the next force is the accepted $X$. [Projection contractions](../vacuum_spatial_tdvp/pump_projected.py) · [Current-root predictor and physical support retraction](../vacuum_spatial_tdvp/pump_spatial.py)

The dimension of $B$ is at most $16N\chi^2$ for storage bond $\chi$. The decoded two-site variation has bond at most $6\chi$. The generator bond is fixed, so the direct source uses local superoperator cores of bond $O(\chi)$ and physical dimension four. At fixed state and work bonds a projected matvec and projected-source sweep take $O(N)$ time. The predictor uses $N\times N$ arrays, and its current implementation factorizes the off-diagonal orbital blocks at each cut, giving a worst-case $O(N^4)$ cost. Its retained paired-site generator rails can take $O(N^3)$ temporary storage when all off-diagonal blocks have full numerical rank. The other leading optional costs are $O(N^2)$ adjacent opening or witness gates at fixed bond and $O(mN\chi^2)$ Krylov-vector storage for $m$ directions. Work and state caps are input budgets and no chart switches to $4^N$ coordinates. High caps can nevertheless saturate a finite chain's two-site frame. At six sites a 36-bond run reaches all 4,096 coordinates. The reported eight-site cap-28 path retains 20,608 of the 65,536 possible coordinates.

## Signed global acceptance

Let $G_j$ be a normalized **positive Gaussian root fitted to the numerical endpoint**. The fit uses physical two-point contractions of $X_j^2$, enforces empty dark support, and measures orbital particle and hole amplitudes by separate positive norms. Any positive candidate works in the inequality, including when the numerical root is non-Gaussian or has a wrong sign. For an anchor $G_i$ with covariance $C_i$, the one-step physical channel on its square is Gaussian with covariance

$$
C'= A C_i A^T + I-A^2,\qquad A=e^{-h\Gamma/2}.
$$

Its positive root is denoted $T_hG_i$. Compute the Gaussian-root distance $d=\|G_j-T_hG_i\|_F$ from the determinant overlap of their oriented particle-hole Slater isometries. Specifically, if $P=\sqrt C$ and $Q=\sqrt{I-C}$, the occupied and empty doubled isometries are $[P;Q]$ and $[Q;-P]$. Singular values of $Q_iP_j-P_iQ_j$ give the sine principal angles. Their cosines' product is the overlap of the two positive canonical roots. Evaluating its log using the sine values protects small distances. [Fermionic Gaussian maps](https://arxiv.org/abs/quant-ph/0404180)

Quantum affinity $\operatorname{Tr}(\sqrt\rho\sqrt\sigma)$ increases under a common CPTP channel. Consequently the Frobenius distance between positive normalized roots is contractive. If $D_i$ bounds the distance of the true root to the accepted anchor $G_i$, then $D_i+d$ bounds its distance to $G_j$. For a stored signed root $X_j$ the verdict is

$$
\|X_j-\sqrt{\rho(t_j)}\|_F
\le D_i+d+\|X_j-\widetilde G_j\|_F+\epsilon_j.
$$

Here $\widetilde G_j$ is a capped numerical tensor made from the analytically positive $G_j$ using unitary Givens gates. The summed SVD tails $\epsilon_j$ bound its distance to $G_j$. Thus a numerical witness can be truncated and sign-indefinite while the allowance still protects the signed bound. Only $D_i+d$ is accumulated. The signed stored-root discrepancy is paid once at the endpoint. The ledger starts at the exact vacuum with $D_0=0$. A wrong-sign test flips the whole root while keeping its square and Gaussian fit identical. The gate reports signed distance two. [Monotonicity theorem](https://arxiv.org/abs/2304.04361) · [Independent noncommuting channel and wrong-branch tests](pump_test.py)

A second contraction constructs $\widetilde G$ from the same fitted numerical witness's *physical* Schmidt spaces. At cut $j$ obtain its Schmidt probabilities from the single-particle Slater projector and retain only the largest $w$ products. Determinants of adjacent Slater overlaps assemble the physical train. If $P_j$ projects onto the retained left space and $d_j=\|(I-P_j)G\|^2$, then $\|G-P_1\cdots P_{N-1}G\|^2\le\sum_j d_j$. Induction follows from $\|G-Py\|^2=\|(I-P)G\|^2+\|P(G-y)\|^2$. This allowance replaces the Givens rotation tails and still evaluates the canonical sign on the actual stored endpoint. The construction uses polynomial single-particle linear algebra and at most $w$ configurations at each cut. [Numerical-witness contraction](pump_certificate.py) · [Shared Slater minors](../coherent_long_time/pump_schmidt.py)

By default the gate refits on every accepted step. A bounded physical-time window may retain a previously accepted numerical fit; it always refits at the initial opening. Inside the window, each endpoint compares directly with $T_{t-t_a}G_a$ from the last numerical anchor at $t_a$. Its bound is $D_a+\|X-\widetilde{T_{t-t_a}G_a}\|_F+\epsilon$. When the window expires, a new fit and its drift become the next anchor. This reduces repeated fitting and avoids summing short-time drift magnitudes that cancel over one window. No forecast supplies a force or repairs a root. The caller commits the returned ledger and root together on acceptance. Rejected proposals leave both unchanged and retry at half width. The journals retain refused proposals and their costs. The bounds use binary64 evaluations of exact-arithmetic inequalities and apply at accepted times.

## Connected experiments

All paths start from the physical vacuum, with one independent off-line scorer for the signed distance. Through six sites it compares every accepted root to an independent dense Slater-sector root. For larger chains a bounded-rank physical Schmidt export of a doubled Slater state gives independent signed intervals at common checkpoints. The exported reference never enters a force, witness or time-step decision. Single-cut discarded weight gives a necessary fixed-bond lower bound. The normalized finite-system TT-SVD or the Slater Schmidt-projection error enclosure gives an achievable upper bound. The gap between these bounds is unresolved representation cost. [Case registrations and scoring](pump_study.py) · [All physical trials](results/pump_summary.csv) · [Matched-time compression and support](results/pump_compression.csv) · [Acceptance trials](results/pump_certification.csv)

At fixed state/work caps 4/6, two Krylov directions and the same midpoint mesh, all four sizes reached $t=0.125$. Each case used 40 correction directions across 20 force stages. The intervals below refer to the common endpoint. Wall times are measured on the shared study host.

| Sites | Maximum tangent dimension | Signed interval | Single-cut floor | Achievable upper at bond 4 | Evolution seconds |
|---:|---:|---:|---:|---:|---:|
| 8 | 1,024 | [0.071057, 0.071060] | 0.03333 | 0.06855 | 0.53 |
| 16 | 2,560 | [0.10452, 0.10456] | 0.03030 | 0.10515 | 0.93 |
| 32 | 5,632 | [0.17454, 0.17468] | 0.02610 | 0.14259 | 2.22 |
| 64 | 11,776 | [0.32828, 0.32864] | 0.02493 | 0.19273 | 6.72 |

The decoded variation reached bond 20 and each small-cap trajectory used 80 projected matvecs. Process high-water RSS was 51, 58, 89 and 247 MiB respectively, measured before scoring this case and possibly including earlier work in the same worker. Increasing predictor-rail and observer costs remain visible even at fixed state bond. Every displayed floor excludes $10^{-2}$ accuracy at this bond. At 64 sites the achieved root is also at least 0.1355 farther from the reference than an independently available bond-four approximation. At eight sites and $T=64$, a completed low-bond diffusion-scale path had peak interval [0.16378,0.16383] and endpoint upper 0.09340. Its final floor was 0.000970, and the normalized achievable upper was 0.00158. At 16 sites and the same state/work caps, the entire low-rank trajectory reached $T=256$ with independently bounded endpoint error 1.09008. Its final floor was 0.000966 and the achievable upper was 0.00227. At 32 sites the 160 s attempt reached 1018 of 1024. A fresh run with the same numerical settings and a larger wall allowance completed all 530 smooth steps through $T=1024$ from vacuum. The checkpoint peak lay in [0.84012, 0.84487], and the endpoint signed error was 0.568396. The first attempt remains in the tables. [Diffusion-time tensors](results/pump_diffusion32_roots.npz)

Increasing the time horizon can make direct compression easier while accumulated dynamical error persists.

Four sites reached $T=16$ with every-step peaks $2.34\times10^{-5}$ and $6.05\times10^{-6}$ on two meshes. On the shared early mesh through $t=0.125$, the current-root proposal gave $8.5\times10^{-6}$ with three correction directions. Removing it gave 0.332 at three directions, 0.0734 at eight, and 0.00287 at 64. The warm correction is valuable during the near-singular opening at this iteration budget. Disabling its trust radius changed the four-site peak by less than the displayed precision. At eight sites, bond four and $T=2$, the dark retraction reduced the sampled peak upper from 0.3801 to 0.1639. These are conditional component comparisons. The positive opening and a check sensitive to the stored sign supply the evidence needed for the pump certificate, even when an early practical case shows negligible sensitivity to a particular numerical control.

At eight sites, cap/work 28/40, independent checkpoint peaks on two meshes through $t=0.125$ had upper bounds $6.07\times10^{-5}$ and $2.98\times10^{-5}$. At that time the bond-28 floor was $1.48\times10^{-5}$ and an achievable upper was $1.88\times10^{-5}$. At cap/work 16/24 the two $T=16$ checkpoint peak bounds were 0.0195 and 0.0218. Six-site cap/work 16/24 paths reached $T=36$ with every-step peaks of 0.00677 and 0.00864. Raising these caps to 36/64 reduced both peaks by roughly two orders of magnitude. Coarse-to-fine errors can increase at fixed numerical rank and force budget.

The size scan fixes a physical time and a tensor budget. It measures global root error and representation tails. It does not determine a Markov-length exponent from the finite pump.

## What the scalable gate established

| Sites and horizon | State/work/witness bonds | Worst signed bound over accepted endpoints | Independent observed peak or checkpoint upper | Outcome |
|---|---|---:|---:|---|
| 4 through 16, two meshes | 16/24/24 | $1.374\times10^{-4}$ and $7.121\times10^{-5}$ | $2.34\times10^{-5}$ and $6.05\times10^{-6}$ | Both completed. Certificate work took 0.95 and 1.39 s. |
| 6 through the diffusion time 36 | 24/36/48 | 0.003785 | 0.000372 | The 0.005 gate accepted the opening and 74 smooth endpoints with a 3-unit window. Certificate work took 1.38 s of 101.8 s. |
| 8 through 1/8 | 28/40/48 | $8.56\times10^{-5}$ | $6.07\times10^{-5}$ | Completed the coarser mesh. The finer gated run stopped at 0.01749 under its time cap. |
| 32 through 0.01 | 10/14/36 | 0.00430 with every-step refits, 0.00407 with a 0.004 window | 0.00301 | Both completed from vacuum. The every-step fits took 31.9 s of 49.7 s. |
| 64 through 0.001 | 6/8/16 | 0.00517 with the Schmidt witness | 0.00249 | Seven accepted endpoints including the opening at $10^{-4}$. The Givens witness with the same three bonds and $10^{-2}$ gate exhausted retries at $t=0.000370$. |
| 32 through 0.01 at a smaller cap | 4/6/16 | 0.00959 through 0.001 | 0.00659 through 0.001 | The $10^{-2}$ gate refused all five smooth-step proposals at the opening. |

An initial 64-site attempt encountered a nonconvergent local divide-and-conquer SVD before the trial journal was written. The two-site gate now retries that factorization with the QR-based LAPACK driver. A regression test checks its retained tensor and discarded weight. The tables contain the rerun. At 64 sites the last refused Givens proposal had a bound of 0.01003, with 0.00682 from internal witness truncations. The independent upper at its previously accepted endpoint was 0.00152. Switching only the contraction of the *same kind of refitted numerical witness* allowed the original physical trajectory to continue. Its final Schmidt witness truncation allowance was $4.65\times10^{-5}$. At 32 sites the Schmidt and Givens fits at state/work/witness 10/14/36 gave bounds 0.00429 and 0.00430 through $t=0.01$ on the same numerical clock. [Per-trial acceptance receipts](results/pump_certification.csv)

At six sites the same 24/36/48 path under a 0.002 gate reached $t=18.9744$ before exhausting its retries. The last proposal had a bound of 0.0020021 and the observed accepted-prefix peak was 0.000372. At cap/work 32/48 a $10^{-3}$ gate reached 12.122 before stopping at a witness refresh. These cases distinguish an insufficient certificate from a measured physical error.

At four sites a tighter $10^{-5}$ every-step gate stopped at $t=1.27490$. Its accepted prefix had measured peak $3.84\times10^{-6}$. At eight sites cap 16 a $10^{-2}$ gate stopped at $t=1.44$ in the requested $T=16$ run. At six sites cap 36 the practical high-accuracy runs reached the diffusion time, while the $10^{-3}$ every-step gate exhausted its wall budget at $t=10.83$ and 9.88 on the two meshes. The 2-unit refit windows extended the checked prefixes to 14.47 and 19.01, with bounds below $6.0\times10^{-4}$. The hybrid and direct sources and the certificate windows were also tested under substantially different host load. Those censored timings establish resource limits for the individual attempts. The raw journals separate assigned work, generator projection, fitting and scoring. [Gated results and rejection counts](results/pump_certification.csv)

## Reproduction

Run the following commands at the repository root. The case dictionaries contain all mesh, force and bond parameters. Either driver accepts any listed case names. Each compressed JSON stores the complete accepted grid, settings, per-stage measurements and any stopped proposals. The summary CSVs regenerate from those files. A separate replay archived eight representative roots spanning the successful four-site long path and the 32-site stress path. All recomputed signed intervals agreed with the archived scores. [Replay receipt](results/pump_replay.json)

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=transition_tdvp.scalable_siip
python3 -m "$m.pump_study" four_coarse four_fine fixed4_8 fixed4_16 thirtytwo_early fixed4_64
python3 -m "$m.pump_study" six_resolved six_resolved_fine eight_resolved eight_resolved_fine
python3 -m "$m.pump_study" diffusion16_fixed4 diffusion32_fixed4 diffusion32_extended
python3 -m "$m.pump_guard_study" four four_fine six six_fine eight thirtytwo_refined sixtyfour_short sixtyfour_schmidt six_diffusion_relaxed
python3 -m "$m.pump_aggregate"
python3 -m "$m.pump_replay"
python3 -m pytest -q transition_tdvp/scalable_siip/pump_test.py
~~~
