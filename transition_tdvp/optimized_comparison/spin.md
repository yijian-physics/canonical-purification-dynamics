# S120 from the original vacuum

Both force prescriptions evolve the connected physical-site canonical root of the interval with unit-rate internal jumps $J_j=\sigma_j^x+\sigma_{j+1}^x$ and endpoint jumps $\sigma_1^x,\sigma_N^x$. In the jump eigenbasis the polarized preparation is the projector with entries $2^{-N}$. The persistent dynamical state is the Hermitian, Frobenius-normalized $X$. Both methods reach six sites and $T=32$ with a maximum signed error below $2.56\times10^{-6}$ over every accepted step on two meshes at full bond. The same settings at seven sites already exceed $10^{-2}$ in the first five steps. [Case-level measurements](results/spin/summary.csv) · [Signed scores, density, CMI and Schmidt comparisons](results/spin/scores.csv) · [Model and interpretation of initial CMI response](https://arxiv.org/html/2610.18983v1#A10)

![Six-site paths, compression errors and frozen force forward errors](results/spin/spin_comparison.png)

## Physical steps and force equations

1. Store the vacuum at time zero. At $h=1/1024$ construct the separate finite-channel Kraus opening, truncating jump number plus twice the no-jump expansion order at $k$. Take the positive root of its Gram matrix in the sparse physical flip basis. Paired-site TT-SVD, Hermitian rounding and normalization give the first time slice. This is the sole event opening in each trajectory.
2. At each smooth stage form the unrounded physical $R=\mathcal L(X^2)$. S-PCG solves $\mathcal S_XY=R$ in the ambient MPO and returns $BB^\dagger Y$. S-II-P solves $(B^\dagger\mathcal S_XB)v=B^\dagger R$ and returns $Bv$. Both use the same gauge-fixed two-site spatial variation space. The previous numerical velocity, when used, is transported to the new coordinates. Shift, budgets, fallback, source and post-compression residuals are recorded. The detailed journals include full physical and projected defects as well as the ambient S-PCG defect before projection.
3. Split $F=\mathcal L(X)+G$. In $s=\sqrt t$, a Lawson midpoint or fourth-order stage applies the exact local Schur multiplier $e^{h\mathcal L}$ to **root** combinations. The smoother uses the selected force backend at each trial root, then Hermitian TT retraction and normalization. A relative step ceiling near the opening controls large changes in newly occupied root amplitudes. The later physical step is capped. A small measured off-diagonal norm allows larger steps near the stationary diagonal manifold. Those steps still evaluate the force.
4. Optionally remeasure $2^N\operatorname{diag}(XX^\dagger)-I$ at the actual candidate and apply a normalized, rounded symmetric diagonal congruence if this lowers the invariant defect. The fast binary-environment version contracts one physical row at a time, sums over its column, and QR-factors its binary prefix before visiting the next site. Its prefix rank is bounded by $\min(2^j,\chi^2)$. It avoids storing two consecutive squared virtual bonds. Its accepted correction agrees with the separate unreduced algorithm on random non-product cases. Use the post-correction endpoint in any certificate.
5. Store the candidate and warm start only on acceptance. Offline signed comparisons use the independent Kraus-factor, physical moment and reduced-fidelity observers. The fast runs supply no online global bound. [Integrator](spin_evolution.py) · [Common force backends](forces.py) · [Binary invariant contraction](spin_balance.py) · [Independent observers](../vacuum_spatial_tdvp/observers.md)

The full-center optimization is available when the configured ambient rank admits all $4^N$ coordinates. For the projected arm the actual variation frame must also span these coordinates. A half-chain contraction implements the ambient Sylvester matvec. No physical target trace or exact root is used. This rank-saturated tier has exponential storage. The optional dense sign-only test diagonalizes the current stored Hermitian root to decide positivity of the shifted Sylvester operator. Its elapsed cost is included. A restricted tangent that appears when a state simplifies at late time can switch to ordinary native projected-product PCG/MINRES. This switch changes the metric and the numerical work while retaining the actual tangent of that stored state. The generic capped runs use MPO Krylov vectors for S-PCG and tensor-network projected coordinates for S-II-P.

## Preconditioner and compression ablations

Let $s_{\mathbf a}=\prod_i\sqrt{p_{i,a_i}}$ from the current local marginals of $X^2$. Work in their local eigenbases. The original normalized product metric uses weights proportional to $(s_{\mathbf a}s_{\mathbf b})^{-1/2}$. The new local-spectrum metric multiplies each element by $1/(s_{\mathbf a}+s_{\mathbf b}+\delta)$, with positive floors. This is a positive inverse metric and equals the inverse shifted Sylvester map for a positive product root away from its numerical floors. The actual $X$ still determines every Sylvester matvec. On small complete charts the spectral table is exact for this separable surrogate. Its application costs are charged. [Metric implementation](spin_metric.py) · [Frozen six-site force audit](results/spin/opening_forces.csv)

A finite-counter implementation keeps the same principle in native tensor-network arithmetic. Replace the two local log-amplitudes by their site averages while retaining the individual local bases. If their difference is $\lambda$, the inverse-sum entry is the product sandwich times a scalar proportional to $\operatorname{sech}(\lambda m/2)$, where $m$ is the difference of the two occupation counts. Track $m$ modulo an odd period, 9 here, using the shortest residue in the final sech. All weights stay positive. Choosing period $2N+1$ realizes the full count difference. The finite period, averaged spectra, and bound of $10^{10}$ on the modeled condition number define the approximation. These are preconditioner parameters. On S-II-P the unrounded metric is contracted directly against the frame. In the ambient solve, applying the counter can create a temporary bond up to nine times its input and the next Krylov vector is rounded to its work cap. The tests check Hermitian symmetry, strict positivity, and the resolved product-root identity. [Tests](spin_test.py)

On the six-site sixth-order opening the independent full-space eigensolve finds $\lambda_{\min}(X)=1.21\times10^{-8}$. The following relative errors measure the forward velocity against that resolved force before the time integrator. Both full frames produce the same values.

| Metric | Budget | Relative velocity error | Relative projected residual |
|---|---:|---:|---:|
| Identity | 32 | 0.00785 | $3.92\times10^{-5}$ |
| Original product | 32 | 0.0607 | 0.00593 |
| Original product | 200 | $6.45\times10^{-6}$ | $9.51\times10^{-8}$ |
| Two-site pair | 48 | 0.00997 | 0.00144 |
| Local spectrum | 16 | $6.73\times10^{-6}$ | $2.87\times10^{-8}$ |
| Local spectrum | 32 | $1.93\times10^{-8}$ | $1.19\times10^{-9}$ |

A further optional speed control uses the Gaussian dilation of the commuting physical jumps. The vacuum Kraus amplitude has rows proportional to $e^{-isJ(\mathbf a)\cdot\xi}$ with independent standard normal $\xi$. Its squared derivative norm is the vacuum average of $\sum J_j^2$, equal to $2N$. The Hermitian dilation bound for the Frobenius norm of the derivative of the left absolute value gives $\|\partial_s X_{\rm phys}\|_F\le2\sqrt N$. A numerical stage may therefore clip $\|F\|_F$ at $\sqrt{N/t}$. Clipping biases a restricted or underconverged variational velocity. The journal recomputes both full and projected defects after a clip and stores the applied factor. This control alone did not eliminate large errors at undersized bonds.

## Measured paths

Both meshes use independent runs starting from the physical vacuum. Peaks use every accepted step when indicated. Scoring and rank diagnostics run after the integrator stops.

| Sites | Root/work caps | Horizon | Arm and mesh | Signed peak | Scope |
|---:|---:|---:|---|---:|---|
| 4 | 16/16 | 32 | Both, 0.65 and 0.32 | $4.8821\times10^{-7}$ | Every step, largest at opening |
| 5 | 16/16 | 32 | Both, 0.80 and 0.45 | $9.83\times10^{-7}$ and $9.34\times10^{-7}$ | Every step, held-out size |
| 6 | 16/64 | 32 | Both, 1.25 and 0.85 | $4.366\times10^{-5}$ and $4.359\times10^{-5}$ | Every step |
| 6 | 24/64 | 32 | Both, 1.25 and 0.85 | $1.064\times10^{-5}$ and $1.439\times10^{-5}$ | Every step |
| 6 | 64/64 | 32 | Both, 1.25 and 0.85 | $2.553\times10^{-6}$ | Every step, largest at $t=0.02215$ |
| 4 | 8/16 | 8 | S-PCG, 1.0 and 0.55 | $4.487\times10^{-4}$ and $4.383\times10^{-4}$ | Every step, counter metric |
| 4 | 8/16 | 8 | S-II-P, 1.0 and 0.55 | $4.487\times10^{-4}$ and $4.383\times10^{-4}$ | Every step, counter metric |
| 6 | 6/16 | 0.5 | S-II-P, 1.0 | 0.00450 | Observation grid |
| 8 | 6/16 | 0.5 | S-II-P, 1.0 | 0.00711 | Observation grid |

At four sites, bond 8, $t=1/8$, the signed errors are 0.00044191 and 0.00044194. Both lie near the exact-root single-cut floor 0.00041435 and the independent normalized TT-SVD error 0.00041435. At six sites, bond 6, $t=1/8$, the measured S-II-P error 0.00450 exceeds the floor 0.00199 and achievable TT-SVD error 0.00289. At six sites, cap 16 and ambient work 64, both arms reach time 32 on two meshes. At $t=1/8$ their coarse-grid signed error is $4.36551\times10^{-5}$ versus a single-cut floor and TT-SVD error of $4.28990\times10^{-5}$. The coarse trajectories take 23.1 s and 23.9 s respectively. The middle two physical sites can span the full six-site tangent chart when both two-site suffix/prefix ranks are 16, even with a smaller central stored bond. A subsequent cap-16 retraction still discards spatial singular values. Raising the work rank while controlling the stored rank brings the evolution within 1.8% of this single-cut floor. [Scores with matched floors and TT-SVD](results/spin/scores.csv)

A seven-site held-out pair used the six-site sixth-order opening and selected force parameters, full state/work cap 64 and a 75 s budget per arm. Its opening error was $6.06\times10^{-9}$ and the first stage's relative full residual was $1.09\times10^{-7}$. By $t=0.005814$ both arms had signed error 0.02381 and negative-part norm 0.01079. The runs stopped before their requested $t=0.125$. The complete tangent and close A/G agreement isolate a common error mechanism at this size. A small opening error and residual still allowed the trajectories to lose the physical branch. At the common $t=1/256$ checkpoint the original held-out error was 0.00985. A subsequent diagnostic that includes all seven flip orders, doubles the Krylov ceiling, tightens the solve and reduces the relative startup step recovered every-step peak $3.26\times10^{-7}$ through this checkpoint in about 64 s per arm. Several settings changed together. Beyond this short interval recovery remains unestablished.

The low-cap fixed grid attempted $N=12,16,24,32$ through $T=32$ for **both** native methods. At 32 sites, cap 3 and five iterations, the ambient run reached 0.028224 with measured path lower bound 0.07748. The projected run reached 0.5 with path lower bound 0.70155. Different attained times preclude an endpoint speedup comparison. These paths already miss a global $10^{-2}$ tolerance in their transient. No 64- or 128-site target was justified by the early accuracy. The finite spin calculation assesses early numerical susceptibility and does not establish a fixed-time algebraic CMI tail. [Censored attempts and intervals](results/spin/summary.csv)

## Timing, certification and historical checks

Fresh single-threaded Python processes alternated arm order for three repetitions at $N=4$, $T=0.125$. Other independent work shared the host. The intervals below are the observed minima and maxima. RSS is the process high-water mark before offline scoring.

| Root/work cap | Peak error | S-PCG median seconds [range] | S-II-P median seconds [range] | Median RSS, A / G |
|---|---:|---:|---:|---:|
| 8/16, native counter | 0.000444 | 9.23 [5.54, 10.78] | 2.62 [2.30, 3.86] | 46.9 / 53.6 MiB |
| 16/16, saturated | $7.28\times10^{-7}$ | 2.59 [2.02, 2.91] | 3.52 [2.15, 4.26] | 69.3 / 53.8 MiB |

At the lower cap the time ranges separate. The saturated intervals overlap and the arms share the same resolved force. Independent tuning can favor a higher cap even at the looser target. Across the six-site coarse full-rank pair, the new binary QR invariant calculation reduced end-to-end time from 183/185 s to 44.3/45.4 s and RSS from 623/699 MiB to about 305/301 MiB at the same measured peak. Those are single paired runs under differing background load. Many multi-case pilot processes share an RSS high-water mark across earlier cases. Use the fresh-process repeat table for memory comparisons. [Repeated timings](results/spin/repeats.csv) · [All path and endpoint target classes](results/spin/targets.csv)

The strict mode is a bounded-size online checker. Starting from the **incoming numerical** $X_i$, contract the one-step Schur channel on $X_i^2$ and compare it with the final accepted $X_{i+1}^2$. Trace-norm contraction yields an additive density ledger. The existing gap-aware ledger converts that bound to signed error. The alternative Hellinger telescope sums $\||X_{i+1}|-\sqrt{\mathcal E_h(X_i^2)}\|_F$ using contractivity of the quantum affinity, then adds $2\|(X_{i+1})_-\|_F$ sign term at the endpoint being checked. A candidate above the threshold triggers rollback of state, prior, witness and ledger before step halving. Both bounds use dense finite-system diagnostics and binary64. They bound accepted endpoints under exact-arithmetic inequalities. Between-step continuous accuracy requires additional segment bounds. [Ledger](spin_ledger.py) · [Inherited derivation](../root_only_certified/local_telescope.md)

On the four-site strict matched pair through $T=32$, maximum accepted signed bound was $3.68\times10^{-6}$ and the actual every-step peak was $7.32\times10^{-7}$. On the three-site strict $T=0.125$ pair, active, lazy and absent numerical witnesses gave the same actual error and bound with fixed dense sign checks. A fresh numerical factor on the opened range seeds the witness. Subsequent fits reuse the repository congruence update and its actual $HH^\dagger$ discrepancy. Witness fits did not improve this dense sign certificate. Its cost and the strict ceiling cases are in the journals. The larger fast MPO runs support offline error claims at scored points.

| Historical check | Re-executed result |
|---|---|
| Four-site underconverged projected midpoint trajectory, $T=0.5$ | Signed peak 0.3997293; exact projected force gives 0.00140134 |
| Four-site frozen underconverged midpoint | Replayed forward error and residual ladders on the actual stored snapshot |
| Six-site diagonal drift, $T=8$ | Archived unbalanced root rescored at 0.00040263; matched balanced root at $1.92\times10^{-13}$ |
| Four-site original connected TDVP, $t=0.125$ | Rerun from vacuum gives 0.00298555 |

[Historical raw checks](results/spin/baseline.json) · [Independent replay driver](spin_baseline.py)

## Reproduction

Run from the repository root with NumPy and SciPy. Each journal contains its full configuration and source, residual, invariant and timing information per force stage. Selected NPZ files store physical root tensors by score index and site. Replay a single saved configuration by passing the journal's config object to the custom driver. Resource-limited attained times depend on the machine and concurrent work.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.optimized_comparison
python3 -m "$m.spin_baseline"
python3 -m "$m.spin_runs" train
python3 -m "$m.spin_runs" matched
python3 -m "$m.spin_runs" coarse
python3 -m "$m.spin_runs" strict
python3 -m "$m.spin_runs" custom --config '{"n":6,"arm":"S-PCG","cap":64,"work":64,"mesh":1.25,"target":32,"order":6,"rk":4,"iterations":32,"rtol":1e-7,"shift":1e-7,"relative":0.22,"range_check":"spectrum","chart":"split","metric":"local-spectrum","fallback_metric":"product","lean_balance":true,"budget":130,"policy":"efficient"}'
python3 -m "$m.spin_open_force"
python3 -m "$m.spin_repeat"
python3 -m "$m.spin_analysis"
python3 -m "$m.spin_figures"
python3 -m pytest -q transition_tdvp/optimized_comparison/spin_test.py
~~~

The archive verification covers 142 attempts, including 97 completed runs, 42 wall censors, two strict-ledger stops, and one inadmissible late metric. It reconciles 5,570 accepted smooth steps, 19,080 force stages and 4,848 offline scores, checks 608 archived numerical roots, and rescores the stored roots through six sites. [Verification receipt](results/spin/verification.json) · [Focused tests](results/spin/tests.txt)
