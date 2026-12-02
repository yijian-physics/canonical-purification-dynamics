# Global signed-root error control for native canonical-purification TDVP

At the SWSSB transition reference rate $\alpha=0.44$, native Galerkin TDVP reached $T=8$ with independently measured signed-root error $4.0344\times10^{-4}$ at ten sites, $7.7327\times10^{-4}$ at twelve and $5.9934\times10^{-4}$ at fourteen. At six sites, an exact-arithmetic audit of the stored bond-eight paths for both force prescriptions bounds **every checkpoint** through the same horizon by $4.5308136\times10^{-5}$. The six-site audit enumerates the odd sector. All reported ring dynamics used tensor contractions throughout. At 32 sites a bond-two continuation reaches $T=8$, but no comparably accurate global late-time result follows from it. [Native runs](ring_results.md) · [Formal binary-path bounds](results/rational_ring)

Both preconditioned force prescriptions reached $T=2$ on the four-site fermion pump and S120. On the refined native mesh their sampled peak signed errors were $7.07\times10^{-4}$ and $8.50\times10^{-4}$. The root-only **native** strict controller resolved $10^{-2}$ over a short interval in both coherent models. A separate **dense** strict controller certified $10^{-4}$ through $T=0.008$ in both, using short physical-channel estimates from the current numerical root. The methods share a force and certificate loop, but physical opening and support enforcement remain model dependent. [Coherent data and openings](coherent_native.md) · [Simplification and held-out results](simplification.md)

## What was compared

The starting branch was verified at \`a3282c0e75cd012dcf37a73ada6274ea5395e0fa\`. The error-equivalence rule and held-out design were committed before the trials at \`e324d52a4de9935ba9154717f5dd9476b517dbf4\`. We reproduced five adaptive baselines, six historical failure/control paths and a later fermion rank opening. On the historical unprotected six-site ring the signed error was 1.414214; enforcing odd support restored 0.052388. On the wrong-sign S120 trajectory the old 100-iteration LSMR result was 0.399729 versus 0.001401 for the matched resolved projected solve. On the saved pathological midpoint, product PCG resolved the same velocity in 28 iterations. The previous 32-site, bond-two independent short-time interval at $T=0.01$ was approximately $[1.758,2.170]\times10^{-5}$. The original long-time reference grid used explicit population vectors. [Historical replay and previous thresholds](results/baselines.json) · [Previous native tier](../spcg_galerkin_scaling/tensor_tier.md) · [Original Method A](../../two_ways_to_evolve_canonical_purification.md)

The only numerical physical state is the square of the Hermitian root. The signed error is $\|X-\sqrt{\rho_\mathrm{phys}}\|_F$ without phase alignment. With $R=\mathcal L(X^2)$, $\mathcal S_X(Y)=XY+YX$, an isometric two-site frame $B$ and $P=BB^*$, the velocities before radial removal are

$$
F_A=P\mathcal S_X^+R,\qquad F_G=B(B^*\mathcal S_X B)^+B^*R.
$$

S-PCG is Method A with its original product preconditioning. S-II-P solves the Galerkin Sylvester system with a projected product metric. Its projected Krylov initialization has no access to an ambient inverse. Exact restricted solves, independent physical scoring and explicit frozen frames are labeled validation tiers. Active, lazy and absent witness policies were matched at common force, support, cuts and time meshes. An auxiliary numerical conditioning tensor in the coherent solver also costs storage and contraction work. [Algorithms, flowchart and pseudocode](algorithms.md) · [Study protocol](protocol.md)

The ring has periodic, unit-rate absorbing/scrambling clocks and starts in the uniform odd ensemble or a separately declared local perturbation. The vacuum fermion pump has open jumps $c_j^\dagger+c_{j+1}^\dagger$ and an empty staggered orbital. S120 starts in the $Z$-polarized state and includes both endpoint contributions of the $X_j+X_{j+1}$ channel. Of 147 native coherent trials, 61 reached the requested horizon and 86 were censored. At six sites an invariant-range pump solve reached 0.0015625 of 0.0016 with signed error 0.0000796. A six-site S120 startup at cap 16 was positive but already had signed error 0.07536. The eight-site attempts stopped before a validated opening. [Coherent coverage and failure audit](results/coherent_audit.json)

The fermion paper establishes a fixed-positive-time Markov-length divergence in its infinite-system setting. Its S120 calculation concerns an algebraic *initial susceptibility* of CMI. These correspond to different physical questions. [SWSSB model and transition](https://arxiv.org/abs/2605.29113) · [Fermion pump, S120 and S125](https://arxiv.org/abs/2610.18983)

## Native accuracy, work and stationarity

| System and prescription | Root cap and horizon | Outcome |
|---|---|---|
| Ring, $N=6$, $\alpha=0.44$, A / G | 8, $T=8$, $h=0.0125$ | Both 641-checkpoint paths have signed error at most 0.000045308136, including initial storage error. Independently measured peak 0.0000129907, endpoint $8.33\times10^{-8}$. Exact integer observer. |
| Ring, $N=8$, $\alpha=0.44$, A / G | 4, $T=8$, historical $h=0.2$ | Endpoint 0.087297 / 0.075125. At cap 8 both reach about 0.006154. |
| Ring, $N=10$, $\alpha=0.44$, A / G | 20, $T=8$, $h=0.1$ | Endpoint 0.00040344 for both. G's peak stored error is 0.001433. At target 0.001 a time-refined endpoint success uses cap 20 versus necessary rank 17. |
| Ring, $N=12$, $\alpha=0.44$, A / G | 24, $T=8$, $h=0.1$ | Endpoints 0.00076999 / 0.00077327, peak 0.001665. At $h=0.05$ the endpoints are 0.00076979 / 0.00077309, also the sampled Galerkin peak. Necessary rank 21, cut-tail floor 0.00059366, odd TT-SVD error 0.00075547. |
| Ring, $N=14$, $\alpha=0.44$, G | 28 / 32, $T=8$, $h=0.1$ | Endpoints 0.00108028 / 0.00059934. At 32, peak over all stored points 0.00190015, cut-tail floor 0.00041503 and TT-SVD error 0.00058863. |
| Ring, $N=16,20$, $\alpha=0.44$, G | 2, $T=8$ | Signed endpoints approximately 0.302 and 0.339. Low storage permits a long trajectory at appreciable physical error. |
| Ring, $N=32$, $\alpha=0.44$, A / G | 2, $T=0.3$ | Independent TT-series signed intervals about [0.000950, 0.26446] / [0.000907, 0.25935]. Accuracy at 0.001 remains unresolved. |
| Fermion / S120, $N=4$, A and G | 16, $T=2$, refined | Endpoints 0.0000692 / 0.0000759; sampled peaks 0.000707 / 0.000850. Coarse-mesh peaks are 0.00489 / 0.00612. |
| Fermion / S120, $N=5$, A and G | 16, $T=0.02$ | Endpoints 0.000659 / 0.000782. Raising the force iteration budget from 56 to 256 resolved the spin startup bottleneck. |

At twelve sites the near-critical Galerkin run used approximately 165 s for evolution, 2.15 s for independent scoring and a worker high-water mark of 151 MiB. Its configured force work cap was 64, and its largest intermediate bond was 960. Comparing only the stored root cap 24 would conceal most of this work. The previous explicit $10^{-3}$ endpoint caps at $N=12$ were 20/24/20 for rates 0.15/0.44/0.80, and 24/32/24 at $N=14$. The new tensor data reproduce some of those endpoint values, but do not validate the entire old grid or establish optimal ranks. Native tables distinguish measured success, a second time discretization, a Schmidt lower bound, and a missing validation. At the three core rates, both native arms at these same twelve-site caps attained endpoint error below 0.001. At 14 sites a cap-28 Galerkin run reached $T=8$ after a stronger sign check and measured endpoint 0.00108028, a genuine miss at 0.001. The cap-32 attempt first stopped at $t=1.7$ because its numerical sign enclosure could not establish positivity. Restarting from the same accepted tensors and widening the sign search, with unchanged force and time mesh, reached $T=8$ in 528 s total with worker peak RSS 579 MiB. This recovers the previous endpoint threshold between the tested caps 28 and 32. The 14-site result still lacks a second time mesh and a comparably sharp root-only certificate. [Native thresholds by time, rate and rank](results/ring_thresholds.csv) · [Coherent representation thresholds](results/coherent_rank.csv) · [Timing, memory and failure reasons](results/ring_cases.csv)

![Native errors and finite-size rank thresholds](figures/ring_native.png)

The $T=8$ ring is still relaxing at the larger validated sizes. At $N=14$ the population distances to stationarity are 0.345, 0.261 and 0.0412 for the three core rates. For a common stationary-distance cutoff $10^{-4}$, the first sampled horizons were 16 at six sites and 32 at eight. Six-site cap-four signed errors at those rate-matched horizons were 0.0293, 0.0524 and 0.0279. For $N=8,\alpha=0.44$, Galerkin's corresponding $T=32$ error was 0.0762. Errors from truncating the locally perturbed initial stationary state are recorded separately. Large-chain late-time comparators and generator residuals carry no certified distance to stationarity. [Matched relaxation horizons and local preparation](ring_results.md)

![Root, work, iteration and resource comparisons](figures/ring_cost.png)

## Two ways to bound a signed trajectory from its stored roots

For a Hermitian interpolating density $\sigma(t_j)=X_j^2$, write $D=\dot\sigma-\mathcal L\sigma$. Duhamel's formula propagates each defect by a CPTP channel which contracts Hermitian trace norm. Thus the sum of the initial density error, integrated defect norms and any explicitly represented jumps bounds the final trace error by $C_\rho$. Reconstruction from the actual stored endpoints already includes the corresponding truncations, repairs and normalization. Powers–Størmer gives

$$
\|X_j-\sqrt{\rho(t_j)}\|_F
\le 2\|(X_j)_-\|_F+\sqrt{C_\rho(t_j)}.
$$

Distance to a positive factor bounds the negative part, and a proven positive stored root eliminates the sign term. The calculation compares linear density, linear root and cubic Hermite density reconstructions. Bernstein coefficients and subdivision give integration bounds without quadrature. Native weighted Schatten, block, and rank–Frobenius bounds retain compression and leakage allowances. In a verified positive range a Sylvester gap improves the conversion. Across 238 independently scored calibration checkpoints, no signed or density error exceeded its evaluated bound. At $N=4,T=0.25$, cap 16, the Galerkin pump and S120 gave actual/bound pairs 0.00491/0.222 and 0.00513/0.283. Hermite subdivision was close to the resolved direct norm integral. The native trace conversion cost about a factor of 1.5 on these coherent runs, lost cancellation in the integrated density defect about 4.0/6.3, and the gap-free conversion from *actual* trace error to root distance about 18.4/18.1. Thus the final square root and missing dynamical cancellation mattered more than further quadrature accuracy. [Theorem, slack definitions, costs and small-system calibration](certificate.md)

![Physical defect calibration and slack](figures/certificate_tightness.png)

A second certificate uses contractivity of $d(p,q)=\|\sqrt p-\sqrt q\|_F$. For each interval, bound the root distance to the short physical channel starting from **that interval's numerical** $X^2$. Sum these local increments and add the terminal sign penalty. A Taylor integral remainder and a positive-part enclosure implement this in dense validation. It is particularly effective near rank opening, where applying a single square root to the entire density ledger is loose. The contraction-only ring refinement uses native Frobenius defect integrals and local positive lower bounds. On the original six-site Galerkin bond-eight mesh it reduced the final bound from 0.15274 to 0.03725. On difficult long paths its denominator can become too small to improve the original bound. For small odd rings an exponential-cost exact rational evaluator implements the channel telescope on the actual binary TT cores. It covers the stored cores, generator coefficients, time coordinates, intermediate arithmetic and square-root rounding. The general native and dense scientific-computing bounds use exact-arithmetic inequalities evaluated in floating point; their algebraic truncation bounds do not enclose every hardware roundoff. [Proof and implementations](local_telescope.md) · [Native telescope receipts](results/ring_root_telescope.csv)

![Outward-rounded finite precision audit versus step size](figures/rational_ring.png)

### Strict global control

Every strict trial keeps the accepted state, force history, factor and cumulative certificate on rejection. The dense controller checks the whole signed-root upper bound against $\epsilon\sqrt{t/T}$ at each proposed stored endpoint. The native coherent guard also imposes its separate density budget. Tightening a trace bound can rescue the current trial; otherwise reduce the step or increase allowed work and stop when the specified resource cap is reached. The following Galerkin results distinguish independent endpoint accuracy from the online acceptance certificate.

| Model, numerical tier | Requested $(T,\epsilon)$ | Attained time | Measured signed endpoint | Online upper bound |
|---|---|---:|---:|---:|
| Four-site ring, strict Hermite | (0.04, 0.0001) | 0.04 | $4.75\times10^{-9}$ | 0.00009914 |
| Four-site fermion, strict Hermite | (0.008, 0.0001) | 0.0010483 | $7.4\times10^{-9}$ | 0.00003620 at stop |
| Four-site fermion, dense channel telescope | (0.008, 0.0001) | 0.008 | 0.0000538 | 0.00009460 |
| Four-site S120, strict Hermite | (0.008, 0.0001) | 0.0010353 | $3.5\times10^{-9}$ | 0.00003597 at stop |
| Four-site S120, dense channel telescope | (0.008, 0.0001) | 0.008 | 0.0000527 | 0.00009610 |
| Four-site fermion, dense channel telescope | (0.1, 0.0001) | 0.1 | 0.0000395 | 0.00009880 |
| Four-site S120, dense channel telescope | (0.1, 0.0001) | 0.06641 | 0.0000299 | 0.00008088 at stop |

For the two short coherent Hermite failures the remaining time allowance was exhausted even after trying widths below $10^{-8}$. In the same $T=0.008$, $10^{-4}$ Galerkin experiment, the dense channel controller used 27 accepted / 8 rejected proposals for the pump and 30 / 11 for S120. Measured evolution and online certificate times were 10.97 / 0.63 s and 8.54 / 0.86 s. Both used root bond 16, zero persistent factor bond and peak reported intermediate force bond 256. The longer S120 run exhausted its 180-proposal ceiling. [Per-run costs and rejection reasons](results/ablation_summary.csv)

The native Galerkin ring at six sites and cap 8 certified the entire $T=0.1$ path at $10^{-4}$, with final bound 0.00008184. At sixteen sites and cap 4 it certified $T=0.02$ at $10^{-2}$ (0.009867); the $10^{-3}$ run stopped at 0.005122. [Native strict acceptance and resource tables](ring_tables.md)

The tensor-only coherent controller completed the four $10^{-2}$ runs through $T=0.004$, with bounds near 0.00885 (fermion) and 0.00869 (spin). Under the 36-proposal ceiling at $10^{-3}$ it reached about 0.00128 and 0.00124. S120's $10^{-4}$ budget rejected the native startup proposal. A dense-root success, a rigorously certified small ring and a general scalable native success carry different computational costs. The strict bound at a **censored** time certifies only the attained checkpoint. A bound larger than the target leaves status unresolved. a directly measured error above target is a measured miss. [Strict native ledger](results/coherent_strict.csv) · [Dense actual, certified, unresolved and unfinished classifications](results/target_classifications.csv)

![Measured signed and density errors and strict budgets](figures/strict_paths.png)

## Which components matter, and does Galerkin become harder at criticality?

A lazy witness performed as well as the full baseline on 20 of 24 held-out fixed-grid comparisons; four pairs involved censoring. Combining all simplifications passed 17 of 24. The ring and S120 passed every held-out pair. The remaining discrepancy was concentrated in the fermion dark sector. Enforcing the dark projector on both arms restored equivalence at the full cap on both meshes; the restricted-cap controls remained censored. At a physical generator switch both native arms opened the rank from 8 to 16. The positive and flipped branches had equal squared densities within $8.0\times10^{-16}$, while their signed errors were approximately 0.000562 and 0.19950. The witness distinguishes branches where it has weight. Physical evolution detects newly populated directions and fixes blind ties. [Decision matrix and failure controls](simplification.md) · [Stored switch measurements](results/coherent_switch.json)

The recommended loop uses the original product metric and a true residual on the admitted range, midpoint integration, a post-storage sign and support audit, an event-specific bridge, and a transactional global ledger when a guarantee is required. Skip a persistent smooth factor only when the sign information can be obtained otherwise. On verified positive ring support a factor-free path is well justified. At small pump caps the physical invariant, accessible frame and work needed for proof govern completion. Identity CG can be cheaper on easy solves, but preconditioning cut 57 identity iterations to 28 at the historical S120 midpoint and rescued the old fixed-budget failure. Step doubling can be replaced by single-trial defect control where certification is affordable. The cheaper embedded error estimator alone did not retain matched computational cost or accuracy on all three models. [Pseudocode](algorithms.md) · [Matched solver, integrator and witness results](simplification.md)

A change of projection order is physically measurable. On independently compressed healthy $N=8,\chi=4$ input at $t=2$ the previous exact Galerkin/ambient relative velocity difference was 13.79%. On the current evolving native root at the same $N,\chi,t$, the discrepancy was about 27% near 0.44 and about 10% at 0.15. The operator condition estimate on those frozen roots was approximately 7.7 and 16.7, respectively. Different roots and gauges must be compared on their own common input. Both low-rank projection and the time integration change that input. At $N=12,\alpha=0.44$, the last independently propagated local error was 0.000352 and the transported prior contribution 0.000435, with vector cosine 0.930. Their alignment accounts for the measured endpoint error. These offline transport diagnostics use no reference feedback. Near-critical Schmidt tails increase the required cap in the sampled sizes, but no additional universal Galerkin critical penalty or asymptotic scaling law is resolved after conditioning, symmetry and representation costs are distinguished. [Frozen common-input results](results/ring_frozen.csv) · [Local error transport](results/error_transport.csv)

The uniform odd initial root has exact bond two and full-exterior CMI $\log 2$. Tracing an exterior site makes the corresponding proper uniform subsystem independent. At $N=14,T=8,\alpha=0.44$ the local/full CMIs are 0.00221 and 0.484; at rate 0.80 they are 0.00128 and 0.659. These different geometries cannot define a single finite-size length. The pump's Gaussian spectra extend to larger sizes in the independent reference tier only. For example the $N=64$ necessary cut ranks for global root target 0.001 are 24, 37 and 50 at $T=0.5,2,8$. S125 local marginals beyond the dense principal-root limit provide local checks only. Neither reference extension demonstrates accurate native dynamics at those sizes. [Finite-size CMI and Schmidt evidence](../spcg_galerkin_scaling/ring_study.md) · [Coherent reference extension](results/coherent_reference_extension.csv)

![CMI geometries, matched relaxation distance and necessary ranks](figures/physical_geometry.png)

## Scope of the evidence

The manifest indexes 327 dense finite-chain trials, 299 native ring runs and 147 native coherent runs. Respectively, 260, 187 and 61 reached their requested horizons. Each other trial retains its attained time and reason. Continuations retain their original shorter-budget records, so these counts describe archived configurations and attempts, not independent statistical samples. The finite-chain checks cover 10,115 signed/density checkpoint comparisons and 3,231 strict acceptance decisions. [Manifest](results/manifest.jsonl) · [Numerical audit](results/verification.json)

| Objective | Status | Result or limitation |
|---|---|---|
| Long-time tensor-only SWSSB evolution | Resolved at selected sizes and caps | Both arms below 0.001 at twelve sites with time refinement; Galerkin below 0.001 at fourteen on one mesh. Long low-cap trajectories can have large errors. |
| Root-only signed-error theorem | Resolved | Piecewise stored-root proof, truncation-aware native contraction, terminal sign and transactional strict acceptance. |
| Fully rigorous finite-precision certification | Resolved on selected small rings | Exact binary-path audit below 0.0001 through $T=8$. General MPO evaluation still needs outward-rounded linear algebra throughout. |
| Common simplified controller | Partial | Shared loop works, with model-specific opening and support. Blanket removal of the witness plus support safeguards fails held-out pump checks. |
| Coherent tensor dynamics | Partial | Four sites through $T=2$, five through $0.02$; higher-size force range, support and root/polar approximation can exhaust resources. |
| Accurate near-stationary large rings | Unresolved | Larger systems still lack simultaneous high-cap long-time convergence, tight independent scoring and sharp native certification. |
| Connection to divergent Markov length | Unresolved | Finite-size rate and geometry effects are measurable. The data do not determine a critical exponent or a Galerkin-specific divergence. |

[Exact reproduction commands, test outputs and integrity checks](reproduce.md) · [Run manifest and numerical hashes](results/manifest.jsonl)
