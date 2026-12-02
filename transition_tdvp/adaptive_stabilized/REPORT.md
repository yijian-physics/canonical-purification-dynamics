# Adaptive canonical-purification TDVP across mixed-state transitions

**Preserving the occupied symmetry sector removed the six-site SWSSB catastrophe. A larger bond was still needed near the transition.** With the same fixed step and bond four, the unrestricted Davidson trajectory ended in the even sector with signed-root error 1.41421. Enforcing odd support at each stage gave 0.05239. On 12-site rings, the smallest tested bonds reaching endpoint error 0.001 at scrambling rates 0.15, 0.44 and 0.80 were **20, 24 and 20**. Independent Schmidt spectra required at least **18, 21 and 18**, respectively. This finite-size increase survives controls for the solver, time step and parity leakage.

**The four-site S120 failure had a different cause.** A capped Galerkin solve missed 99.94% of the force on a saved midpoint. Our adaptive, root-only PCG method finished with CP error 0.000156 on S120 and 0.000167 on the fermion pump. It used one physical opening on each of those meshes. Its worst errors at the requested times were 0.000204 and 0.000226. The specified local tolerance was 0.0001.

| Question | Evidence and status |
|---|---|
| Can the primary root-only method follow all three stress tests? | **Resolved on the tested meshes.** S-PCG completed all three. The coarse unrestricted SWSSB and S120 Galerkin failures were independently reproduced. |
| What does a positive witness establish? | **Resolved for the frozen controls.** A restart improved stalled fits, sometimes nearly reaching the PSD oracle. An accurate factor can also fit a positive root entirely in the wrong sector. |
| Do all solver choices give reliable trajectories? | **Partial.** Step doubling improved coherent full-bond accuracy. The iteration-limited S-Galerkin guard censored an early S120 trajectory. At restricted bond the two converged force prescriptions also differ. |
| Does strict reference-assisted A+ finish? | **Conditional on correction, bond and tolerance.** Anchor-only A+ exhausted its coherent-model retries. A separate density-defect Newton extension finished both coherent models at both tested tolerances. A fixed insufficient SWSSB bond failed. |
| Does criticality increase bond requirements? | **Observed for some sizes, preparations and thresholds.** Both representation tails and dynamical errors increase over a band of rates. Some tested bond thresholds are flat. |
| Do these data resolve a diverging Markov length? | **Inconclusive.** Global parity contributes to full-exterior CMI. The local finite-window test resolved no near-critical decay length. |

![Signed-root and density errors at common times for the three physical models](results/primary_accuracy.png)

## Equations, data flow and controller

The stored normalized, Hermitian MPO is $X$. Its vectorization is the candidate canonical purification. The factor MPO $H$ approximates $X$ by $HH^\dagger$. On a smooth segment differentiating $\rho_X=X^2$ and linearizing $H^2$ at fixed $X$ give

$$
\mathcal S_X(F)=\mathcal L(X^2),\qquad
\mathcal S_H(\delta H)=X-H^2,\qquad \mathcal S_C(Y)=CY+YC .
$$

The root-only controller reads the numerical MPO pair, generator, known invariant support, and user-set numerical budgets. A separate observer evaluates $\rho_{\rm ref}$ and its positive root after the controller has made its decision. The primary 64-case driver stores scores for every accepted internal checkpoint and every requested observation. The broader scan and its general cross-checks score the common observations, with numerical trial diagnostics stored separately. It also scores the raw candidate when the applied terminal witness repair changes it. The specialized rate scan evaluates independently propagated reference populations after numerical trajectories have been computed. Only strict A+ and its earlier hybrid controls receive an independently propagated density for updating the solution. The initial physical preparation is common. [Root controller](controller.py) · [Scoring driver](experiments.py) · [Independent physical checks](results/reference_checks.jsonl)

### Force and occupied support

Let $R=\mathcal L(X^2)$, $B$ be the isometric real two-site Hermitian variation frame and $P_T=BB^*$. The two variational prescriptions are

$$
F_1=P_T\mathcal S_X^+R,\qquad F_2=B(B^*\mathcal S_X B)^+B^*R .
$$

S-PCG uses the repository’s restarted product-preconditioned ambient linear solve. S-Davidson expands a residual-preconditioned subspace for the same linear equation. S-Galerkin uses unpreconditioned LSMR on the second equation. Exact controls use the signed stage eigenvalues in the ambient inverse or the eigenvalues of the projected operator. The relative cutoff is $10^{-12}$. Discarded source components include kernel pairs and opposite-sign denominators. The principal matched runs subtract the radial component in both prescriptions. A separate fixed Galerkin ablation retains the original radial convention. Full-frame Galerkin and ambient inversion agree in exact arithmetic. [Solvers and original conventions](../exact_solver_comparison/force_diagnostics.md)

On SWSSB the constrained variation obeys $\delta X=P_{\rm odd}\delta X P_{\rm odd}$. The model generator preserves this entire block, including coherences. We restrict the source, inverse force and tangent velocity, and truncate at each midpoint, endpoint, opening, and factor reconstruction with separate bra/ket prefix charges. The Schmidt values of all allowed charge blocks compete for the **same total bond cap**. Hermitian conjugate channels are paired at degenerate cuts. This construction supports general odd operators. An exactly diagonal input permits the simpler diagonal charge-block factorization. A companion arm enforces diagonality. The restricted fermion arm projects onto the empty alternating dark orbital and measures leakage again after truncation. That projector is dense and can be incompatible with the chosen bond. The Galerkin arms solve on the existing full tangent frame before masking the decoded velocity. Building a basis restricted in advance to both support and tangent constraints is a distinct variational choice. S120 uses its physical generator with both crossing-bond boundary channels and no reference-derived support mask. [Support and retraction code](controller.py) · [Symmetry-preserving TT-SVD](../exact_solver_comparison/diagnostics.py) · [Generator and switch tests](test_evidence.py)

For a confirmed rank opening the incoming kernel projector $Q$ has $Q\mathcal S_X(F)Q=0$ while $D=Q R Q$ can be nonzero. The physical channel acts temporarily on the **accepted numerical** $X^2$. Its leading opened root scales as $h^{1/2}D^{1/2}$ and the factor seed as $h^{1/4}D^{1/4}$. Changing the sign of a root mode $s$ increases its squared distance to the witness product by $4s\|H^\dagger u\|^2$. The positive channel root resolves any tie. The controller checks the actually stored pair. A midpoint trigger requires confirmation from the accepted incoming root, including a check for support rotation. [Opening algorithm](../rank_opening.md)

### One transactional attempt

~~~text
Save the incoming X, H, time, root/factor caps and accumulated local estimate.
On each trial interval probe the incoming root and the numerical midpoint.
    When the numerical input confirms a physical opening, apply its finite channel,
    seed H, choose the signs, constrain and truncate both outputs, then audit storage.
    Otherwise solve the chosen Sylvester equation on each of the two numerical stages.
    Restrict the velocity, remove its radial part, and retract the midpoint and endpoint.
    Fit H to the candidate and apply the guard below.
From this same checkpoint, form one full step and two half steps with the same policies.
Compare their signed roots, density matrices, negativity, support and event decisions.
Commit the two-half-step pair only when the estimate and all enabled guards pass.
On rejection retain the complete checkpoint. Retry at smaller h or larger allowed cap.
On budget exhaustion return the attained time, reason, and last accepted pair.
~~~

In the endpoint CSV, a solver flag means that a solve missed its own stop criterion. An unresolved stage means that the enabled reliability guard refused the velocity. For example, the S120 time-only Galerkin ablation carried 397 flagged initial solves among 660 attempted stages with the guard disabled.

The principal retraction projects onto support, truncates, normalizes, takes the Hermitian polar magnitude, then truncates and normalizes again on the same support. Common-retraction controls change the force backend alone. The named historical methods keep their original storage order. Dense absolute-value and positive-part oracles are separately measured on frozen inputs. Taking $|X|$ preserves $X^2$ before truncation. Both a positive-part projection and subsequent compression can change the density. A factor product can also acquire negative eigenvalues when rounded.

Each force record includes the true residual, force norm, radial and support measures, and saved solver attempts. A missed stop criterion, stage displacement above 0.15, or an ambient range estimate $h\|r\|_F/\min_{\rm kept}|x_i+x_j|>0.2\,{\rm tol}$ triggers tighter solves. The default budgets are 100, 400 and 800, with progressively tighter tolerances. Refinement checks the original residual and the change in the used velocity. The spectral estimate concerns only the retained ambient range. Gauges, dropped components and the projected equation are audited separately. A signed root with a resolved negative eigenvalue routes a requested PCG solve to Davidson. Any unresolved forcing that survives the enabled checks produces a rejection.

For normalized signed candidates, the embedded discrepancy is $d=\|X_h-X_{h/2,h/2}\|_F$. We use $d/3$ for smooth midpoint trials. Openings, repairs, cap changes or resolved branch/truncation moves use $d$. The principal tolerance is $\mathrm{atol}=10^{-4}$ with zero relative term. Steps grow by at most two with safety 0.9. The floor is $10^{-7}$, with at most 16 successive rejects or 4,000 attempts. The coherent principal meshes use the same one-channel preparation to 0.001 as the fixed controls. A separate experiment subjects even this first opening to full-versus-half testing. At a fixed cap the controller can fail. In the variable-cap arm an observed truncation larger than eight local tolerances requests a larger numerical root cap before committing. These rules use no reference Schmidt tails. A capped retry can detect a large inverse response, but an agreed pair of small local updates supplies no global CP-error bound. [Configuration and actual attempts](results/root_trials/)

### Active witness, restart and strict hybrid

~~~text
At the current raw X, solve S_H(delta H) = X - H².
Try damped increments and keep factors that reduce the actual post-cut distance.
On stagnation evaluate a degree-32 Chebyshev approximation to sqrt(max(X,0)).
Fit this competing seed for up to three more Newton updates at the independent H cap.
Keep the better factor. A passive fit returns the raw root.
For active feedback, round and normalize HH†. Accept if negativity and witness distance
decrease, the physical-density displacement is small and forbidden weight stays small.
If a requested repair fails its guards, reject the time step.
~~~

The polynomial is scaled by $\|X\|_F$, evaluated by a matrix recurrence and shifted to vanish at zero. It only reads the numerical candidate. The unrestricted oracle factor $\sqrt{X_+}$ is used for scoring. Its distance is $\|X_-\|_F$, the least possible over all PSD approximants. The compressed oracle provides an achieved value at a fixed factor cap. Our linked guard tolerates negativity up to $\max(10^{-12},0.1\,{\rm tol})$. A proposed correction must improve negativity and witness distance by more than $10^{-12}$, obey $\|\Delta\rho_X\|_1\le\min(0.01,4\,{\rm tol})$, and increase forbidden weight by at most $10^{-12}$. These are dense small-chain checks. The earlier three-step guard with its fixed 0.01 density limit is a separate control. [Witness fitter and guards](witness.py) · [Same-candidate measurements](results/adaptive_frozen_witness.jsonl)

Strict A+ carries a factor/root pair and also queries the independent physical density at both ends of a trial. It retains the previous study’s physical anchor $0.95\rho_{\rm in}+0.05I/d$ for its predictor, compares the warm pair and predictor, and uses the original factor-to-root reconstruction in its correction. For $E=X^2-\rho_{\rm target}$ its two bounds are

$$
e_{\rm CP}\le 2w+\sqrt{\|E\|_1},\qquad
e_{\rm CP}\le 2w+\|E\rho_{\rm target}^{-1/2}\|_F,\qquad
w=\|X-HH^\dagger\|_F .
$$

For the first bound, $\|X-|X|\|_F=2\|X_-\|_F\le 2w$ and Powers–Størmer bounds the distance between the two positive square roots. For the second bound take eigenvectors of $|X|$ on the left and $\sqrt{\rho_{\rm target}}$ on the right in their Sylvester difference equation. Each denominator is at least the right-hand positive eigenvalue, yielding the weighted defect shown. We use the second bound only for a fully resolved positive target spectrum. Singular states retain the full physical trace-norm defect, including outside-support components. Bounds are numerical a posteriori checks relative to the independently propagated target. Eleven independently repeated reference checks found maximum exponential-propagator density disagreement $1.21\times10^{-15}$ and tight DOP853 disagreement $3.15\times10^{-14}$.

~~~text
Predict with the incoming physical anchor and try the original factor correction.
If enabled, refine with the dense two-Sylvester density-defect correction.
Reconstruct and truncate at the working, factor and root caps. Evaluate valid bounds.
Commit only if the smallest applicable bound passes the declared tolerance.
On a miss, try the next allowed cap. Otherwise bisect from the old accepted pair.
Stop on exhausted bisections. Record every candidate, including rejected accurate roots.
~~~

This implementation uses MPO storage, tensor tangent projection and the existing tensor variation frame. Global dense spectra, constrained truncations, the conditioned-force audit, witness distances and the generic physical opening still limit the general code to small systems. The larger ring scan works within the invariant diagonal algebra and is identified separately below.

## Matched stress tests and physical failures

The score $e_{\rm CP}=\|X-\sqrt{\rho_{\rm ref}}\|_F$ uses the signed normalized stored root. Peak CP means the maximum at common requested times. The endpoint data also include the maximum over all accepted internal times. Density error is the **full trace norm**. Forbidden weight is even-sector population on SWSSB and dark-orbital occupation on the pump. Tiny magnitudes below $10^{-12}$ are marked accordingly. Dashes denote inapplicable or unavailable fields. Writing $X_-=(-X)_+$, the measured sign contribution satisfies

$$
e_{\rm CP}^2-e_{\rm abs}^2=4\operatorname{Tr}(X_-X_{\rm ref}),\qquad
\|X-|X|\|_F=2\|X_-\|_F.
$$

Over all 4,537 accepted updates and 64 initial checkpoints of the primary driver, the largest residuals in these identities were $5.55\times10^{-15}$ and $3.33\times10^{-15}$. The maximum absolute trace drift was $1.78\times10^{-15}$ and no populated witness distance fell below the measured negativity. The historical fixed runs come from the earlier numerical revision. Seventeen newly executed trajectory replays matched every compared recorded time, and the six freshly reevaluated frozen states use the identical saved tensors and right-hand sides. [Earlier 215-case study](../exact_solver_comparison/REPORT.md) · [New replay data](results/replay.jsonl) · [New endpoint and failure table](results/root_endpoints.csv)

### Six-site uniform odd ring, scrambling rate 0.44

Bond four, $T=8$, observations every 0.2. The variable-bond row starts at four and permits eight. The broader scan uses a sparser set of observations and consequently can select a different adaptive mesh.

| Arm | Final CP | Peak CP | Density trace norm | Absolute-root error | Negative norm | Witness distance | Forbidden weight | Steps accepted / rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 (fixed) | 0.052388 | 0.052388 | 0.080003 | 0.052388 | 0 | — | &lt;1e−12 | 40 / 0 |
| I (fixed) | 1.4142 | 1.4142 | 2 | 1.4142 | &lt;1e−12 | 1 | 1 | 40 / 0 |
| II (fixed) | 0.079609 | 0.079609 | 0.043398 | 0.079609 | 0.053839 | 0.088338 | 0.0056992 | 40 / 0 |
| I-active (fixed) | 0.052392 | 0.052392 | 0.080036 | 0.052392 | &lt;1e−12 | 0.00039279 | &lt;1e−12 | 40 / 0 |
| S-PCG | 0.052798 | 0.053392 | 0.071549 | 0.052798 | 0 | 0.00020415 | 0 | 117 / 1 |
| S-Davidson | 0.052798 | 0.053392 | 0.071549 | 0.052798 | 0 | 0.00020415 | 0 | 117 / 1 |
| S-exact | 0.052798 | 0.053392 | 0.071549 | 0.052798 | 0 | 0.00020415 | 0 | 117 / 1 |
| S-PCG, bond 4→8 | 4.5363e-06 | 0.00013068 | 7.4266e-06 | 4.5363e-06 | 0 | 0.05045 | 0 | 54 / 2 |

At $t=5.2$ on the failed historical I state, the even sector carried 0.000480 of the squared root norm and 0.948 of the squared exact force norm. Davidson agreed with that projected exact velocity. Complete sector transfer survived a sign correction on the final positive root. With the new fixed Davidson/Hermitian predictor, the common-retraction structural ablation reproduced 1.41421 unrestricted and 0.05239 with odd support alone. Time adaptation alone also rescued this particular Davidson trajectory. Both restricted source/force and restriction only at retraction finished at 0.05280 with S-PCG. Thus support enforcement is a sufficient reproducible intervention here. The data do not establish that a particular floating-point perturbation must initiate the error.

At criticality with bond four the endpoint Schmidt lower bound is 0.04469. On the principal mesh, raising only the factor cap from four to eight improved the fit without changing final root accuracy. Increasing the **root** cap from four to eight on measured truncation brought the endpoint error to $4.54\times10^{-6}$ and the peak at requested times to $1.31\times10^{-4}$. At bond eight, fixed steps 0.2, 0.1, 0.05, 0.025 gave endpoint errors $2.39\times10^{-5}$, $5.61\times10^{-6}$, $1.36\times10^{-6}$ and $3.36\times10^{-7}$. The larger peak errors include the initial transient.

### S120 four-spin interval with physical boundary channels

Bond 16, common opening to 0.001, followed by 48 geometrically spaced intervals to $T=0.5$.

| Arm | Final CP | Peak CP | Density trace norm | Absolute-root error | Negative norm | Witness distance | Forbidden weight | Steps accepted / rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 (fixed) | 0.0014013 | 0.0014013 | 0.0022199 | 0.0014013 | 0 | — | — | 49 / 0 |
| II (fixed) | 0.39973 | 0.39973 | 0.0024336 | 0.0014492 | 0.19987 | 0.64249 | — | 49 / 0 |
| EII (fixed) | 0.0014013 | 0.0014013 | 0.0022199 | 0.0014013 | 0 | &lt;1e−12 | — | 49 / 0 |
| II-active (fixed) | 0.0013842 | 0.030628 | 0.0023394 | 0.0013842 | 0 | &lt;1e−12 | — | 49 / 0 |
| S-PCG | 0.00015571 | 0.00020353 | 0.00025523 | 0.00015571 | 0 | 6.1938e-12 | — | 64 / 0 |
| S-Davidson | 0.00015571 | 0.00020353 | 0.00025523 | 0.00015571 | 0 | 6.2028e-12 | — | 64 / 0 |
| S-exact Galerkin | 0.00015571 | 0.00020353 | 0.00025523 | 0.00015571 | 0 | 6.2042e-12 | — | 64 / 0 |

At the old $t=0.0673499$ trial midpoint the two exact prescriptions differed by $4.85\times10^{-10}$ on a full frame. Against exact Galerkin, LSMR’s **relative forward errors** were 0.999408, $9.95\times10^{-6}$ and $5.35\times10^{-9}$ at caps 100, 240 and 800 (last at tighter tolerance). The old failed endpoint had a sign contribution of 0.15978 to squared CP error, positive-branch error 0.001449 and maximum endpoint-buffer CMI error only $5.03\times10^{-6}$ nats. Adaptive time control alone on the new Hermitian Galerkin predictor reached final error 0.000229 while its sampled trajectory reached **0.0164**. The endpoint alone conceals that excursion.

S-Galerkin with the default tightening policy stopped at $t=0.00204252$ after seven accepted intervals and 13 rejections. At the minimum width, its 800-iteration projected residual was $9.67\times10^{-7}$ on a source of norm 9.31. It narrowly missed the original relative residual guard despite an estimated change of only $1.57\times10^{-11}$ in the refined step. Changing only the initial/tight budgets to 240/2,400 finished with error 0.00015571, 64 accepted steps and zero rejections. A separately labeled small-system arm that fell back to the dense **same projected equation** on seven unresolved stages also finished at 0.00015571. This is evidence that the default stop was conservative. It also demonstrates why reporting a stopped run's small attained error as a final error would give a misleading comparison.

### Open four-site fermion pump

The preparation, time mesh and cap match S120. The jump is $c^\dagger_j+c^\dagger_{j+1}$ and the protected orbital has alternating signs. Gaussian evolution supplies the independent root.

| Arm | Final CP | Peak CP | Density trace norm | Absolute-root error | Negative norm | Witness distance | Forbidden weight | Steps accepted / rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 (fixed) | 0.0015345 | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e−12 | — | &lt;1e−12 | 49 / 0 |
| II (fixed) | 0.0015345 | 0.0015345 | 0.0019045 | 0.0015345 | 1.4307e-12 | 1.5656e-11 | &lt;1e−12 | 49 / 0 |
| EII (fixed) | 0.0015345 | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e−12 | 1.5504e-11 | &lt;1e−12 | 49 / 0 |
| S-PCG | 0.00016658 | 0.00022568 | 0.00019164 | 0.00016658 | &lt;1e−12 | 3.1483e-09 | &lt;1e−12 | 62 / 0 |
| S-Davidson | 0.00016658 | 0.00022567 | 0.00019163 | 0.00016658 | &lt;1e−12 | 3.1721e-09 | &lt;1e−12 | 62 / 0 |
| S-Galerkin | 0.00016658 | 0.00022568 | 0.00019164 | 0.00016658 | &lt;1e−12 | 3.1652e-09 | &lt;1e−12 | 62 / 0 |

The opening handler audits the known support of the rounded root and witness separately. Across 28 archived constrained opening paths the largest factor support defect among passing paths was $7.19\times10^{-15}$. The failed bond-two fermion opening had factor support defect 0.108. [Opening support replay](results/opening_factor_support.json)

With the bridge deliberately disabled the early exact-force replay ended at 0.10938 at $t=0.002$. The bridged replay reached 0.000812. Testing the opening itself with step doubling took eight rejected attempts over the full adaptive trajectory and still reached final error 0.000167. Exact empty-dark projection and the unrestricted full-bond S-PCG gave the same final accuracy to the shown precision. At bond two, projecting and rerounding could not preserve the dark support at the startup tolerance. The constrained run stopped at zero. Unrestricted bond-two S-PCG and S-Galerkin reached 0.58046 and 0.58509. Their exact-solver counterparts agreed with their respective iterative endpoints. On the shared restricted-bond snapshot, switching the order of projection and inversion changed the common-radial force by 0.41994 (4.75%). LSMR’s forward error on its own equation was only $4.81\times10^{-7}$ relative. Thus both finite-bond representability and the variational prescription matter. [Common-stage force data, cutoff, gauges and residuals](results/frozen.jsonl)

In a separate three-site experiment the pump evolved numerically to 0.04. At the switch time we imposed its known empty dark support, removing $2.71\times10^{-8}$ in root norm, then activated only the former dark creation jump for 0.008. The old generator confirmed no opening. The new channel increased rank from four to eight. The previous witness tied four signs and the enriched witness resolved all four. The dark occupation reached 0.00796808516. The new density agreed with the channel on its numerical input to $8.14\times10^{-16}$, while the independently scored CP error remained 0.0007445. This distinguishes successful branch selection from erasure of earlier integration error. [Switched-generator experiment](results/switched_pump.json)

![Frozen force reliability, historical active repair and parity leakage on the catastrophic meshes](results/interventions.png)

At local tolerances $10^{-3},10^{-4},10^{-5}$ the S-PCG S120 endpoint errors were 0.000328, 0.000156 and 0.0000488. The fermion errors were 0.000360, 0.000167 and 0.0000550. At $10^{-4}$ the accumulated local estimates were 0.000857 on S120 and 0.000658 on the pump. In contrast, the S120 time-only Galerkin trial accumulated estimates of 0.000885 while its sampled peak root error was 0.0164. The coarse/fine paths can share an inaccurate force. They test consistency under time refinement, and their agreement does not certify the absolute trajectory.

The five-site fermion and S120 short runs to 0.04 at bond 16 reached errors 0.000141 and 0.000171. The native six-qubit, three-cell realization exhausted the enabled force checks before its first positive observation. Its last accepted internal time and error are recorded alongside all other censored cases. [All general trajectories and reasons](results/root_endpoints.csv)

### Can the projected product metric improve the solver?

On the positive resolved range, the product congruence gives $M_T=B^*(Y\mapsto WYW)B$. For a nonzero Hermitian variation $Y=Bv$, its quadratic form is $\|W^{1/2}YW^{1/2}\|_F^2>0$ for positive definite $W$. In a frozen diagnostic we explicitly projected both the identity and product-metric CG trials onto the same resolved positive eigenspace. At the S120 midpoint and relative residual tolerance $10^{-7}$ the product metric reduced iterations from 37 to 21 and forward error from $1.15\times10^{-8}$ to $1.96\times10^{-9}$. On the fermion seed iterations instead increased from 12 to 23 and forward error from $1.66\times10^{-8}$ to $1.54\times10^{-6}$. We excluded the signed S120 endpoint from CG. This check used a dense range projector to keep the null gauge identical and was not used to advance any reported trajectory. [Positive-range implementation](tangent_preconditioner.py) · [Original residuals and comparative forward errors](results/projected_product_pcg.jsonl)

## What active witness fitting and strict acceptance changed

The frozen comparisons use 17 previously stored numerical states, 84 fits, identical initial factors and the same post-cut objective. On the failed S120 endpoint, replacing only the exact linear solve had previously left the fit at 0.64249. A polynomial restart followed by damped Newton lowered the distance to **0.20504**, close to the unrestricted optimum 0.19987. Its active proposal exceeded the density-displacement allowance. On the positive wrong-sector SWSSB endpoint, the restart lowered the distance from 1 to 0.000163 at factor bond four and $2.22\times10^{-8}$ at factor bond eight. The root still had CP error $\sqrt{2}$. The local factor objective detects positivity, regardless of which physical sector the root occupies.

On a held-out bond-two fermion state, restarting lowered the fit distance from 0.033512 to 0.033215 at the same bond. Raising the factor cap to four gave 0.000410. On the two held-out six-site rings at rates 0.40 and 0.48, restarts occurred but no endpoint root repair was indicated. Switching restarts off gave identical final and peak root errors. On the coarse unrestricted Davidson mesh, the fixed legacy guard accepted four corrections and finished at 0.05239. The tighter linked guard at the same fixed step stopped at the first rejected repair, leaving $t=4.2$ as the last accepted time. Altering more than one guard criterion or changing the time grid can change the nonlinear trajectory. [Witness study, oracle repairs before and after compression](witness_study.md)

![Witness distances before and after restart and bond changes](results/witness_restarts.png)

**Strict A+ outcomes.** The independent-density hybrid with the original six anchor correction passes exhausted its four bisection levels on both coherent models at both $10^{-3}$ and $10^{-5}$. At $10^{-5}$ it reached only 0.000125 on S120 and 0.001 on the pump. On the rejected S120 candidate at 0.001 the observed CP error was only $1.44\times10^{-13}$, but the numerical bound was $4.34\times10^{-5}$. This differs from the prior fixed-grid A+, which returned the best candidate even when its bound missed. The earlier A0+target and fixed A+ controls remain available on the same grids. [Earlier predictor/corrector cross and measured bound misses](../exact_solver_comparison/REPORT.md)

A separate **dense two-Sylvester corrector** first solves $\mathcal S_X(\delta X)=\rho_{\rm target}-X^2$, then $\mathcal S_H(\delta H)=X-H^2+\delta X$, using the same reconstruction, line search and certificate. It never receives the future square root. This extension finished all requested observations at both tolerances. At $10^{-5}$, the following bounds apply to actual accepted endpoints.

| Model and caps | Accepted / rejected | Final CP error | Peak accepted CP error | Final bound |
|---|---:|---:|---:|---:|
| S120, root/factor 16 | 49 / 0 | 1.513e-06 | 4.424e-06 | 3.027e-06 |
| Fermion, root/factor 16 | 49 / 0 | 3.188e-14 | 3.618e-10 | 1.94e-07 |
| SWSSB, root/factor 8 | 40 / 0 | 2.997e-11 | 1.406e-10 | 4.237e-06 |

At SWSSB bond eight the anchor-only arm also completed at $10^{-5}$, with 51 accepted steps and 11 rejections. At fixed bond four neither target tolerance could be reached across the trajectory, consistent with the independently measured endpoint floor 0.04469. Allowing the cap to increase to eight completed both targets. Even with root cap eight, a separate fixed factor cap of four prevented certification at $10^{-3}$ under these budgets. Raising just the factor cap restored completion. The full set of 18 strict cases includes every rejected candidate, every accepted bound and the first failed interval. [Strict hybrid records](results/strict_summary.jsonl)

![Strict endpoint bound, actual CP error and rejected attempts](results/strict_certificates.png)

## Resources for accurate SWSSB trajectories

The uniform odd ensemble is the main preparation. Separate measurements start from a 10% local perturbation of the odd stationary state. We used ten rates from 0.15 to 0.80 and sizes 6, 8, 10 and 12. Rates 0.40 and 0.48 were reserved for validation. The long-time grid scores times 0, 1, 2, 4, 6 and 8. Discrete path accuracy uses the maximum over these times. The 588 specialized cases include intermediate integer caps, a tolerance sweep from $10^{-3}$ to $10^{-6}$ on selected grids, the local preparation, and separate late-time runs. All 588 finished. A finished run whose error exceeds a target counts as a failure to meet that target.

For the larger scan we exploit the invariant diagonal algebra. If $x_i=X_{ii}$, the resolved ambient force is $[M_\alpha(x^2)]_i/(2x_i)$. We apply the two-site tangent projection and odd-charge TT-SVD at a fixed total cap, with signed step doubling and a negativity rejection rule. This arm has no fitted factor. It provides a model-specific, independently implemented comparison to general S-PCG, whose allowed odd block includes coherences. Their retraction and controller policies differ. At six sites, bond four and rates 0.15, 0.44 and 0.80, general S-PCG gave 0.02926, 0.05276 and 0.02774 on the scan observations. The diagonal-sector solver gave 0.02927, 0.05279 and 0.02774. At eight sites and rate 0.44 the general odd-operator solver gave **0.087296** at bond four and **0.0061513** at bond eight. The specialized results were 0.087294 and 0.0061513. All six eight-site general cross-checks reached $T=8$. The largest endpoint difference from the diagonal-sector scan across rates 0.15, 0.44 and 0.80 and caps four and eight was $2.07\times10^{-6}$. Both critical general runs retained exactly zero measured forbidden weight. [General-operator comparisons](results/scan/general.csv) · [Invariant-sector algorithm](scan_tdvp.py)

The table compares 12-site uniform trajectories at $T=8$. The necessary integer rank comes from the maximum tail on any cut. The achievable cap is a direct normalized odd TT-SVD of the exact reference. The smallest tested dynamical bond uses only completed runs, the declared global target and the listed time grid.

| Rate | Necessary, error 0.001 | Achievable tested TT-SVD cap | Successful endpoint / sampled path, 0.001 | Successful endpoint / sampled path, 0.01 |
|---|---:|---:|---:|---:|
| 0.15 | 18 | 20 | 20 / 20 | 10 / 10 |
| 0.44 | 21 | 24 | 24 / 24 | 12 / 12 |
| 0.80 | 18 | 20 | 20 / 20 | 10 / 10 |

At six sites the $10^{-3}$ endpoint criterion required bond eight at all three rates. At eight sites the $10^{-2}$ endpoint threshold was eight at all ten rates, while some sampled paths already required ten. On 12 sites at rate 0.44 and bond four, the dynamical endpoint error was 0.1256 against a reference floor near 0.088. At bonds 8, 16, 32 and 64 the errors fell to 0.02811, 0.003051, 0.000205 and 0.0000711. The floor alone is therefore an incomplete estimate of the error of an evolved root. Tightening the local tolerance from $10^{-4}$ to $10^{-5}$ at full diagonal bond reduced the 12-site critical peak from $1.57\times10^{-4}$ to $3.87\times10^{-5}$. Unresolved targets are marked at the largest tested cap. [Full endpoint, path and floor tables](results/scan/endpoints.csv) · [Bond thresholds](results/scan/bonds.csv)

![Tested global-error bond thresholds versus rate, system size and observation criterion](results/scan/bond_thresholds.png)

![Fixed step, adaptive tolerance and root-bond convergence](results/convergence.png)

**Finite time versus stationarity.** At $T=8$, the 12-site critical population still had full $L^1$ distance 0.1534 from stationarity. The study independently determined the first observation among 8, 16, 32, 64 and 128 within $10^{-4}$ of the stationary population, then used that time for an additional comparison. At 12 sites the corresponding times for 0.15, 0.44 and 0.80 were 64, 64 and 32. Their bond-four CP errors were 0.08999, 0.15275 and 0.09277, with floors 0.05050, 0.09224 and 0.05728. The largest bond-four reference floor at $T=8$ occurred at 0.50 for sizes six and eight, and 0.48 for ten and twelve. For stationary states it occurred at 0.50 at all four sizes. The measurements resolve a band of enhanced difficulty. They do not locate a thermodynamic critical exponent. [Stationary, local and finite-time results](scan.md) · [Reference spectra, cut entropies and information profiles](results/scan/reference.jsonl.gz)

**Two CMI geometries.** With $A$ a single site, a two-sided buffer $B$ and the full remaining ring $C$, the uniform odd state has CMI $\log 2$ even though its root has bond two. The second geometry uses an ordered arc of one site, a contiguous buffer, and one site, tracing out the other arc. Its initial local CMI vanishes. For the 12-site critical reference at $T=8$ the local CMI across widths zero through four was 0.005477, 0.001951, 0.001118, 0.001312 and 0.002264 nats. It increases at the largest widths. Only the 12-site 0.80 profile at this time passed the declared finite-window exponential criteria. It gave a length of 1.09 sites, formal regression interval 0.90–1.38, and 1.16 or 0.98 on dropping the first or last width. Adjacent deterministic buffers are correlated. No near-critical screening length was resolved. The infinite-chain theorem for the coherent fermion pump establishes infinite Markov length at finite positive time. For S120 the established algebraic result concerns the initial susceptibility. [Fit ranges and sensitivity](results/scan/cmi_windows.csv) · [SWSSB model](https://arxiv.org/abs/2605.29113) · [Coherent models and supplement](https://arxiv.org/html/2610.18983v1)

![Canonical-root representation floors and full-exterior versus traced-exterior CMI](results/scan/representation_cmi.png)

## Conclusion and reproducibility

On these small systems a physically invariant occupied support, checked on the stored root, is the most direct remedy for the SWSSB sector-transfer failure. S120 instead calls for a check on the accuracy of the *used force* and separate measurement of the signed root. The fermion opening needs a finite physical update. Adaptive time stepping improves the coherent trajectories, but neither a local tolerance nor a small factor distance supplies a global CP target. Strict hybrid bounds can supply that additional information when an independent physical density is available.

The next experiment should extend the near-stationary **root-bond threshold** comparison to larger even rings using a genuinely symmetry-blocked MPO implementation, with a separate budget for verified force errors. Compare both endpoint and observation-path thresholds at physically matched distances from stationarity, and measure local CMI after tracing the exterior. This directly tests whether the modest finite-size excess in bond requirement persists.

The 64 primary runs include **55 completed and nine censored** trajectories. The latter include configured force-budget failures, guarded repairs that exceeded their displacement limit, and a restricted-bond dark-support failure. All 600 size/rate runs, comprising 588 diagonal-sector cases and 12 general cross-checks, reached their requested times. Eleven of 18 strict hybrid cases completed. The remaining seven preserved their last certified checkpoint. The optional generic interacting model and extension to 14–16 sites were left outside the measured grid. The 64 instrumented primary jobs used about 1,690 summed elapsed process-seconds on this host, and the 588 specialized integrations used about 655. Workers ran concurrently. These figures document the runs and their different instrumentation.

The starting branch tip was `5d18f32`. The numerical implementation and data are pinned at `b53ad51`. All 245 repository pytest tests and four standalone benchmark drivers passed. [Starting revision](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/5d18f320f8d5c271a0bc647dbb48a449327ea4d9) · [Measured revision](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/b53ad5170bd8f0cb9f0eb7806c8dcab4db45d2cb)

The [reproduction instructions](reproduce.md) cover the environment, numerical tolerances, checks and figure commands. [Complete run manifest](results/manifest.jsonl) · [Validation](results/validation.txt) · [Numerical integrity checks](results/integrity.json)
