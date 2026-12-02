# General projected Sylvester evolution in off-critical chains

The physical-site S-II-P solver meets a **1% global signed-root target at every accepted time** through $t=8$ on all three off-critical benchmarks. It reaches **64 sites for the vacuum fermion pump**, **20 sites at all three SWSSB rates**, and **16 sites for dephased S120**. The 16-site pump also passes through $t=24$. The 24-, 32- and 64-site pump runs use the same state/work caps of 16/32, jump-fit radius six and four projected MINRES iterations per fresh stage. A separate full-rank finite-range spin chain passes at 512 sites through $t=4$ with caps 6/12.

[Reference-free command and reproduction](reproduce.md) · [All trajectory results](results/trajectories.csv) · [SWSSB](ring.md) · [S120](spin.md) · [Pump](pump.md) · [Vacuum opening](opening.md)

## What the algorithm evolves

The state is a normalized Hermitian MPO $X$. At each stage take the real orthonormal two-site tangent frame $B$ at the current physical root. Compute

```text
b    = B* L(X²)
A(v) = B* (X Bv + Bv X)
```

The generic source takes a qubit Liouvillian MPO and contracts it with two copies of the current root. For generator bond $D$ and root bond $\chi$, the source contracts operator rails of bond $D\chi$ against the second root. The ring uses its diagonal, odd-sector specialization and records its additional source compression. Applications can supply optimized source contractions for the same equation. The real tangent action is symmetric, so MINRES uses a fixed number of coordinate vectors as the iteration cap grows. It recomputes the true residual before declaring convergence. The residual is measured before radial removal and force compression. A stage hitting its cap reports the measured residual and a convergence flag. Global signed errors below are measured independently. [Generic MPO implementation](mpo.py) · [MINRES implementation](solver.py) · [Paige and Saunders' description of MINRES](https://web.stanford.edu/group/SOL/software/minres/)

A previous force projected into the new frame gives the simplest initial iterate. The pump production command uses the jump fit below. After the solve, remove the radial component along $X$, round the force to the work bond, advance the physical-site tensors with embedded BS3(2), and round back to the root cap. An accepted endpoint force can be reused at the next first stage. The pump and S120 start from the polarized vacuum with a separate positive finite-channel opening. The ring starts from the uniform odd ensemble with fixed support. The existing controller works in square-root time after the opening, and S120 can use the physical Lawson split. Conditional sign probes monitor the state. The benchmark openings use the positive channel branch. The general MPO interface takes an opening rule from the caller for rank-deficient initial data. Model-specific openings and symmetries remain inputs to this general force method.

## Why off-critical dynamics can still be difficult

Even the positive product root $X=x^{\otimes N}$ can give an exponentially ill-conditioned Sylvester equation. On unrestricted Hermitian matrices, the largest and smallest eigenvalues of the anticommutator are $2\lambda_{\max}(x)^N$ and $2\lambda_{\min}(x)^N$. Its condition number is consequently $\kappa(x)^N$, despite exact spatial bond one. Projection changes the spectrum and the physical source selects directions within it. Spatial correlation length alone gives insufficient information to choose a Krylov iteration budget. This distinction explains why a residual tolerance requires a trajectory experiment at the intended size and accuracy.

For a local generator term $\mathcal L_W$, the optional initial guess uses the reduced density $r_W=\mathrm{Tr}_{\bar W}(X^2)$ contracted from the **current** root. Put $Y_W=\sqrt{r_W}$. Solve the local equations
`{Y_W,F_W}=L_W(r_W)` and `{Y_W,Q_W}/2=F_W` on resolved support. Their composition in the eigenbasis of $Y_W$ is $(Q_W)_{ab}=2(\mathcal L_W r_W)_{ab}/(s_a+s_b)^2$. Sum the local operators $Q_W$ into a short-range MPO and use $B^*\{\sum_W Q_W,X\}/2$ to start the **full** MINRES solve. Window size bounds the dense regional work. Operator rails cross only cuts inside their windows. The numerical threshold for the squared denominator is relative to the local maximum density eigenvalue.

If $X=Y_W\otimes X_{\bar W}$, the local contribution gives exactly $F_W\otimes X_{\bar W}$. The exterior cancels before inversion, even when its eigenvalues are tiny. On correlated states the same construction is an approximation whose quality depends on the jump and its window. The projected solve always tests its residual against the physical global equation. At the vacuum the local inverses require the positive opening first. The supplementary spin benchmark below shows when this cancellation pays off. Applying the same prescription to the onsite-gain vacuum pump with a one-site buffer was unstable at eight sites and cap 12. Its prefix upper exceeded one. [Window algorithm](local_response.py) · [Pump ablation](buffered_pump.py)

## Fitting jumps to the signed physical root

A second general initial guess works directly with the signed tensor. For each physical jump `J`, choose a neighborhood of supplied operator strings `W_a` and fit `Z = Σ z_a W_a` by minimizing `||XZ − JX||F`. Both its Gram matrix and cross moments are contractions of the current root. On full support the unrestricted solution would be `X⁻¹ J X`. The initial tangent uses the anti-Hermitian part of the corresponding doubled-chain jump rotation, summed over jumps and projected into the two-site frame. The ansatz supplies one starting vector. MINRES still evaluates the complete many-body source and projected anticommutator, including directions outside the fitted subspace. For a general noncommuting root the fitted rotation itself is approximate. [Signed jump construction](pump_signed.py)

The compiler accepts arbitrary complex product strings, their coefficients in each jump, and a list of allowed indices for each fitted operator. It contracts just the Gram entries those lists need, reuses common prefixes, and closes identity suffixes against a shared backward sweep. The pump dictionary contains the supplied onsite fermionic creation operators with their Jordan–Wigner strings. Its coherent bond jumps are sums of two dictionary entries. The fast pump adapter encodes the resulting rotation as an exact pair MPO. The general implementation can instead apply the word rotation directly. Tests compare both encodings and verify the Gram reduction on complex noncommuting words. The pump benefits from approximate closure of its jump operators on this dictionary. Other generators can require larger dictionaries or a different initial guess. [Compiler and reusable seed](word_gram.py)

At a fixed four-site buffer on each side and a stored bond of 24, the 32-site coefficient fit falls from 2.03 seconds to 0.0834 seconds on the same numerical root, with relative coefficient difference 1.53e-15. The number of shared transfers is 718, 1,678 and 3,598 at 16, 32 and 64 sites. These are coefficient timings only. The full force still pays for source contraction, the global Krylov actions and compression. [Benchmark inputs and timings](results/fit_profile.json)

At 12 sites the radius-four seed alone misses at $t=8$ with peak lower bound 0.010982. Four projected MINRES corrections lower the peak upper bound to 0.005401. For the compiled implementation, increasing the buffer from four to six at 24 sites lowers the peak from 0.011066 to 0.002042 at essentially equal measured cost (240 versus 239 evolution seconds). The same change at 32 sites lowers it from 0.01364 to 0.002551. At the 24-site radius-four miss an independently constructed root of the same bond attains error at most $2.67\times10^{-6}$. Increasing the radius changes the numerical update while keeping the root storage fixed. The regular production command now defaults to radius six. [Force and seed ablations](pump.md) · [Same-bond comparisons at the worst states](results/pump_capacity.json)

The 64-site run completes 128 updates through $t=8$. Its peak upper is 0.005785 and its terminal upper is 0.003670. The independent same-bond construction attains an upper of 0.0001773 at the evolved trajectory's worst time, $t=1.695$. Evolution took 398 seconds plus 66 seconds for independent scoring. Of 388 fresh stages, 357 meet the requested relative residual before radial removal and force compression. In a separate N8 audit, 145 of 187 force stages meet that target before compression and 119 afterwards. The accuracy criterion uses the signed root along the trajectory. The earlier pump-specific study tested a stricter 0.001 target and longer horizons. These results establish the 0.01 target only at their stated horizons. [Complete 64-site trajectory](results/pump_fastwide64.json.gz) · [Earlier pump-specific study](../pump_scaling/REPORT.md)

## Comparison at fixed signed-root accuracy

The dimensionless error is $\|X_{\rm TDVP}-\sqrt{\rho_{\rm ref}}\|_F$ with $\|\sqrt{\rho_{\rm ref}}\|_F=1$. A path passes only if it completes the stated horizon and the independently measured upper error for **every accepted physical endpoint**, including the opening, is at most 0.01. We preserve incomplete runs, proven misses, and completed paths with insufficient observer resolution. The observer never supplies a force or an acceptance test. The global targets refer to the numerical endpoint mesh. The paired dimensions below give root and force work caps. Evolution and observer costs are recorded separately on a shared host.

| Off-critical generator | Sites | Horizon | Root/work cap | Peak signed error or upper bound |
|---|---:|---:|---:|---:|
| SWSSB absorbing, α = 0.15 | 20 | 8 | 20/40 | 0.004447 |
| SWSSB absorbing, α = 0.30 | 20 | 8 | 20/40 | 0.007082 |
| SWSSB active, α = 0.80 | 20 | 8 | 20/40 | 0.003212 |
| SWSSB absorbing, α = 0.15 | 22 | 8 | 20/40 | 0.005527 |
| S120, onsite dephasing γ = 1 | 8 / 10 / 12 | 8 | 6/12 | 0.002503 / 0.003424 / 0.004246 |
| S120, onsite dephasing γ = 1, marginal initial force | 16 | 8 | 6/12 | **0.009843** |
| Vacuum pump, previous-force start, opening to 0.05 | 12 | 8 | 16/32 | 0.005994 |
| Vacuum pump, radius-four jump fit | 8 / 12 / 16 | 8 | 12/24, 16/32, 16/32 | 0.002672 / 0.005401 / 0.007740 |
| Vacuum pump, radius-six jump fit | 24 / 32 / 64 | 8 | 16/32 | **0.002042 / 0.002551 / 0.005785** |
| Vacuum pump, radius-five jump fit | 16 | 24 | 16/32 | 0.002529 |

![Global signed-root accuracy through the transient and out to time eight in the three off-critical models](named_paths.png)

The curves join accepted endpoints. For the 16-site S120 curve the transient includes a conservative reference-error allowance that varies with the observer used at each time. The dotted line denotes the common 1% target.

**SWSSB.** Holding state/work bonds at 20/40 and the integration tolerance fixed, tightening the force solve brought the N20 absorbing α=0.15 peak from 0.04184 down to 0.004447. At the latter run's worst time an independent same-bond approximation achieved 0.004119. The larger error of the loose solve was largely avoidable. The identical conservative solver controls also pass at α=0.30 and 0.80. The ring observer expands the finite-chain distribution and grows exponentially. [Ring controls and representation comparison](ring.md)

**S120.** At N12 all 91 fresh projected solves reached relative residual $10^{-5}$ through time 8 in 865 operator applications. The worst root is the opening. A same-bond reference approximation there achieves about 0.000152 against the evolved 0.004246. At 16 sites a marginal force guess and the same 6/12 caps give a peak upper bound of 0.009843 through time eight. All 94 fresh solves converge (679 projected actions). The terminal upper bound is 0.000231. The original 16-site observer gave broad transient intervals. A positive window comparator plus its independently measured density residual resolves the difficult early endpoints. The 8-time-unit replay transfers 14 previous bounds after comparing the new and archived physical tensors, with maximum distance below $2.5\times10^{-15}$. All 33 accepted endpoints are covered. Evolution took 40 seconds, compared with 136 seconds for standalone global scoring including the earlier reference construction. The best earlier specialized N8 route remains cheaper than the unpreconditioned, fully resolved N8 run. [S120 ablations and independent checks](spin.md) · [Verified 16-site path](results/spin/full_path_T8.json)

**Fermion pump.** Without a jump fit, the N8 previous-force route passes through time eight in 231 evolution seconds with peak 0.008514. Only 176 of 361 fresh solves meet their requested residual. The N8 signed-fit run with four corrections passes at a smaller cap in 11 seconds with peak 0.002672. At N12 a longer physical opening to 0.05 and cold restarts at times one and four also pass through time eight with peak 0.005994 in 520 evolution seconds. Intermediate opening times are independently scored. On a supplementary mixed initial state that removes vacuum rank opening entirely, cap 12 and 32 previous-force MINRES iterations still miss 1% at N8 through $t=4$ (peak 0.02124). Both the transient and the smooth-stage solver affect global error. [Pump controls](pump.md) · [Opening study](opening.md)

## A general Liouvillian MPO on hundreds of physical sites

For an independent mixed-state test, the physical chain has overlapping jumps $\sqrt{0.8}\,Z_{j-1}X_jZ_{j+1}$ and $\sqrt{0.4}\,Z_j$, with missing boundary operators omitted. The Lindbladian is unitarily equivalent by nearest-neighbor controlled-Z gates to onsite X and Z dephasing. Its dissipative gap is 0.8 for every size. The initial state is the same circuit applied to an inhomogeneous product of full-rank one-site states with three Bloch components. The circuit gives a signed physical-root observer of bond at most four for all times. The evolution uses the physical Liouvillian MPO, the initial physical root and, when enabled, the local generator terms. It operates on a connected physical chain. The known finite-depth transformation makes this a favorable, exactly checkable family.

| Sites | Start for MINRES | Peak error through T=4 | Evolution seconds | Matvecs |
|---:|---|---:|---:|---:|
| 32 | Previous force | 0.000502 | 7.45 | 441 |
| 64 | Previous force | 0.000507 | 19.02 | 603 |
| 128 | Previous force | 0.005749 | 29.13 | 754 |
| 128 | Local Sylvester estimate | 0.000569 | 45.26 | 428 |
| 256 | Previous force | **0.06625** | 141.44 | 2,234 |
| 256 | Local Sylvester estimate | **0.001456** | **75.87** | **522** |

At 256 sites both runs have the same state cap 6, work cap 12, 32 allowed MINRES steps per force, relative residual target $10^{-4}$, and local time tolerance $3\times10^{-4}$. The previous-force run ends at 0.000667 despite its large transient miss. With the local estimate, 88 of 88 fresh solves meet the requested residual and the terminal error is 0.000304. At 128 sites the estimate reduces operator applications. Its setup increases the overall time at a target the previous-force run already met. [Generator, root and reproducible benchmark](cluster_study.py)

![Size sweep and the signed transient with matched 256-site settings](cluster_accuracy.png)

At the same 1% target and the same bond, the **retuned previous-force** N256 run also passes. A deeper solve at relative tolerance 1e-6 gives peak 0.000564 in 103.49 seconds and 2,196 actions. The window-assisted run meets the stated target in 75.87 seconds and 522 actions. Both give ample margin at 1%. Timings depend on host load and refer to these configurations.

At **512 physical sites**, a smaller local time tolerance of 8e-5 with a relative solver target of 0.001 brings the maximum signed-root error to **0.005769** through T=4. The run uses the same cap 6/12, 143 fresh forces, 336 global operator applications and 173.41 seconds of evolution. All fresh solves meet their requested tolerance. At the coarser local time tolerance 3e-4, the same solver and seed give peak 0.01316 despite terminal error of 0.00108. An attempted T8 path with tighter force tolerance and the coarser time control stops at t=2.76 on budget. The local time control matters even when the exact state stays compact.

## What controls the cost

At fixed root bond, generator bond, window width and number of Krylov steps, a full force evaluation uses polynomial tensor contractions. The Lanczos solve stores a fixed number of tangent-coordinate vectors. For a fixed-range Liouvillian MPO the per-site tensor work repeats along the chain. A local-response seed adds exponentially sized dense operations in the chosen window. A product-word seed instead pays for the retained word pairs and their distinct transfer prefixes. The generic product-word input and coefficient matrix can themselves take quadratic storage when the dictionary has one string per site. A common-prefix dictionary makes the evaluated transfer count much smaller in the pump. Larger root bonds, wider fits and more accepted steps all affect total evolution time.

The three models favor different controls at the same signed tolerance. The SWSSB absorbing ring needs a tighter force solve, S120 reaches the target at low bond with an accurately resolved solve, and the vacuum pump benefits most from a better local initial force followed by a few unrestricted projected corrections. The full-rank control isolates time-stepping error and the cost of the starting force at fixed exact root complexity. Fixed state/work caps in these comparisons make each tradeoff measurable. The reference-free CLI also exposes the existing adaptive bond controller through `--max-cap`.

The dense SWSSB and S120 observers become expensive before the production evolution exhausts the available sizes. All global trajectory claims concern sampled endpoints, and conditional sign probes can miss global negative eigenvalues. General fixed-accuracy scaling for arbitrary off-critical generators and arbitrarily long times remains open. [Machine and numerical environment](results/environment.json) · [Repository regression](results/regression.txt) · [Archived study integrity](results/integrity.json)

The cross-model table reconciles 121 run records and 6,107 accepted endpoint observations, including repeated trajectories, solver ablations and budget-limited prefixes. The repository regression passed 590 tests and four executable benchmark drivers. [All trajectories](results/trajectories.csv) · [Package checksums](results/SHA256SUMS)
