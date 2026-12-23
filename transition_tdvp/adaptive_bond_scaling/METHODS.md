# Experiment and validation

[Results](REPORT.md) · [Reproduction](REPRODUCE.md) · [Frozen policy grid](data/plan.json)

## Physical sequence

Sites are numbered from zero on an open chain with odd $N=2m+1$. The input is the physical principal root at $t=\ln 2$ in the [archived preparation convention](../multilayer_scaling/METHODS.md). We retain its interleaved row and column ordering and the supplied numerical approximation. The [input register](data/system.json) records file hashes and tensor digests. Missing zero-coupling sizes use the same exact physical dimer export. No solver receives dual variables, sectors, reference densities, benchmark labels or a loss signal.

A sweep applies the following map for $j=0,2,\ldots,N-3$ in ascending order.

$$
\rho'=(1-p)\rho+pF_j\rho F_j,\qquad F_j=X_jX_{j+2}.
$$

After each sweep $\ell<D$ the next operation is conjugation by

$$
U_a=e^{-i\pi V Z_a Z_{a+1}/8}e^{-i\pi Y_a Z_{a+1}Y_{a+2}/4},
\qquad a=2((\ell-1)\bmod m).
$$

The right factor acts first. The bulk control adds $\lfloor(m-4)/2\rfloor$ inside the modulus. The primary probabilities are $2\times10^{-6}$ and $1/2$. There are $M=mD$ baths and $D-1$ kicks. The split schedule counts all sixteen substeps per update and uses $p_s=[1-(1-2P)^{1/16}]/2$. A reference for a shorter run is the corresponding prefix through its last bath. Solvers always restart from the common physical input, since the policy may depend on the total bath count.

## Loss and omission

For width $w$ the clamped window begins at $\min(\max(0,j-\lfloor(w-3)/2\rfloor),N-w)$. Use $A=\{j,j+2\}$, $B=W\setminus A$, $C=W^c$. We store pre-minus-post changes in $S(AB)+S(BC)-S(B)-S(ABC)$ in nats. For baths, the $BC$ and $B$ terms cancel. Loss equals the global entropy gain minus the window entropy gain. Each gain is nonnegative for a mixture of unitary conjugations. The global gain is bounded by the classical binary mixing entropy. Thus $0\le L_w\le h_2(p)$. A kick need not be local to $A$. Its signed change is measured separately at the fixed central pair $j=\lfloor N/2\rfloor-1$. It never contributes to bath counts.

A small path requires every bath upper bound at both widths four and six to be at most $10^{-4}$. Each layer and width with a bath lower bound at least $0.1$ is flagged by a positive large count. Widths three through six and actual selected lift windows are retained separately. For split schedules, losses telescope over consecutive identical partitions. Group losses are saved on the final substep and checked against an independently evolved merged schedule.

The bath-free reference $\sigma$ uses the same preparation and all coherent pulses. The all-identity branch in the exact mixture gives $\rho_k\ge(1-p)^k\sigma_k$. Operator monotonicity of the square root and unit trace imply

$$
\|\sqrt{\rho_k}-\sqrt{\sigma_k}\|_F^2
=2-2\operatorname{Tr}(\sqrt{\rho_k}\sqrt{\sigma_k})
\le 2[1-(1-p)^{k/2}].
$$

We measure the distance directly wherever the full root is available. The selection rule for the uniform extension tests 100 sweeps first and retains it when the final lower bounds exceed 1% for both couplings. Neither solver enters that selection.

## Implementations held fixed

The measured evolution runs in [a fresh worker](worker.py) with no scoring. The driver supplies physical MPO cores, a chronological operation list, $M$ and numerical settings. Its log carries opaque digests for offline auditing. Solvers cannot access the observer through this interface.

**Lift.** The [adaptive implementation](../adaptive_drive/adaptive.py) uses the inherited local response predictor, neighboring contexts and polar fit. It can expand the fitted interval from three up to six sites and retains up to twenty exterior directions in the predictor. For tolerance $\epsilon$, each of the $w-1$ affected cuts keeps the smallest positive rank with $\sum_{i>r}s_i^2\le\epsilon^2/(w-1)$. The last center is normalized. Conversion uses $\min(\epsilon,0.0025)$ across $N-1$ cuts. The physical rank ceiling is nonbinding. A resource stop after an oversized accepted state is distinct from imposing a truncation ceiling. The numerical transfer setting is `tail1500`, or 0.0015 for bath updates. The seven budgets are recorded in the grid. The legacy `cap32` control keeps its original cut $3\times10^{-5}$.

**S-II-P.** The published path uses `Controller(M, stopping="legacy", budget="legacy")` with the overlap predictor, projected midpoint corrections and orbit acceleration disabled. The projected update solves $B^\dagger\{Y,Bv\}=B^\dagger\mathcal L(Y^2)$ on the current MPO tangent space. The [projected policy variants](../adaptive_drive/projected.py) change the numerical scale and iteration ceiling. The inherited published, short, economy and lean settings use (scale, iterations) of (1,17), (1,2), (1.6,3) and (2.5,1). The additional tight variant uses (0.6,2). The grid lists available policies. The timing file records which were executed. The legacy endpoint maps $p=1/2$ to exposure 20. References use the exact half mixture.

Both primary methods split the coherent gate using a 0.001 norm budget over the two affected cuts and normalize. The suffix `hi` requests 0.0003 in sensitivity tests only. A narrower solver tolerance does not change the 1% global criterion. The cap-32 runs at 11 interacting spins exceeded the storage screen immediately after conversion. A separate [archived-policy control](cap_control.py) reproduces the original twelve-event prefix byte for byte. The [same-input replay](diagnose.py) changes only the ceiling used for the second kick.

## Reference validation and sign

- [Physical observer](reference.py) at 9 and 11 spins. Evolve the even-sector density, recalculate its principal positive root, check residuals and covariance and propagate the bath-free root by conjugation. All candidate components enter the score, including parity leakage. The reference uses the [previous full-spin validation](../noncommuting_drive/data/validation.json).
- [Driven zero-coupling groups](LARGE.md) for 13–63 spins. The independent observer merges every group touched by a kick and allows up to five coupled dimers. It does not keep assuming a product after a pulse. On overlapping sizes the largest root discrepancy was below $1.7\times10^{-8}$. Signed contractions switch to a stable QR distance near coincidence.
- [Interacting sector observer](THIRTEEN.md) at 13 spins. Check all off-block entries before using the remaining symmetries. The largest weak block reached dimension 3072. The 4096-dimensional even roots are stored temporarily in complex64 after checking cast error. The all-sector score contracts the physical matrix in slabs in double precision. The maximum observed cast error was below $3\times10^{-8}$.
- Full-root allowances of $2\times10^{-7}$ and CMI allowances of $10^{-10}$ or $10^{-9}$ are empirical, supported by overlap, convergence and residual tests. Omission uses twice the root allowance. The mixture inequality itself is analytic. A floating-point grade is not an interval-arithmetic proof.

For raw signed distance $e=\|Y-\sqrt\rho\|_F$ use bounds $\max(0,e-r-2\times10^{-6})$ and $e+r+2\times10^{-6}$. A pass requires the upper bound strictly below 0.01 for the input, conversion and every accepted event through completion. A lower bound at least 0.01 is a miss. Overlap with threshold is uncertain. Neither signs nor norms are optimized in grading. A stop, a miss and an unavailable reference have separate fields. Later states on a failed path are diagnostic only.

For the 19-spin bulk schedule the fourth kick exceeds the reference block limit. At events 40–49 of the weak path we instead measure the distance to the propagated bath-free root and enlarge $r$ by the analytic omission envelope plus accumulated numerical displacement of the reference gates. These rows have `center=sigma`. They bound the full error, with no point estimate of the actual loss or omitted distance there. The analytic $h_2$ ceiling applies to remaining weak baths. Strong outputs beyond event 39 remain ungraded.

### Support and error attribution

Reshape each normalized doubled root into a matrix with the candidate window as rows. The optimal unitary overlap is the nuclear norm of $B_W A_W^\dagger$. Thus $d(W)^2=2-2\|B_W A_W^\dagger\|_*$. Reduced factors, parity partitions and direct polar residuals avoid explicit doubled-window gates. We allow both reference errors by the triangle inequality. See the [dimer calculation](DIMER.md), [driven windows](WINDOWS.md), [large groups](LARGE.md) and [13-spin bounds](THIRTEEN.md) for precision checks and unresolved intervals.

At the first selected lift failures, repeat the support minimization with the actual incoming state. If the optimum is $d_{\rm in}$, the observed error is $e_{\rm post}$ and the final split displacement is $\delta$, then $\max(0,e_{\rm post}-\delta-d_{\rm in})$ bounds excess fitting error from below, subject to numerical allowances. The difference of incoming and exact-input optima is bounded by the preceding error. The error change of an exact coherent conjugation is zero. Recorded coherent displacements bound compression contributions. These are separate diagnostics, not an additive decomposition.

## Timing, coverage and limits

[Predeclared settings](data/plan.json) were frozen before solver timing. The accuracy signal never chooses a gate, retry or step. Exploration expanded offline within the grid. Wall allowances are 20, 65, 180 or 480 seconds, with the balance passed to the projected solver. The soft peak RSS check is 2050 MiB. A lift bond above 256 stops the path before the next call. Boundary checks permit overshoot. Timings include setup, conversion, failed calls, internal retries, projected work, compression and kicks. Preparation, separate observer evolution, grading, serialization and plots are excluded. Peak RSS includes the worker interpreter and allocations. Working bonds are maxima of reported ranks, not byte estimates.

Every numerical library was requested to use one thread. Several jobs shared the machine. Alternating order was used for the historical comparisons and representative repeat batches. Some transfer repetitions ran separately. Wall timers and CPU speed were sensitive to concurrent load. The three initial interacting historical projected attempts stopped, then three additional paired attempts ran with lower contention. Repetitions without snapshots inherit grades only after checking the input, conversion and every accepted output digest against independently graded states, including the preserved baseline for the longer 11-spin repetitions.

The design targets 9 through 63 spins at depths 5, 10 and 20. Complete small-system references cover both couplings at 9 and 11 and both at 13 for depth 5. The larger depth-5 sequence uses zero coupling only. Deep larger runs would exceed the audited coupled region. Larger interacting preparations and driven observers were outside this campaign. The support-only scan reaches 99. A width bound, an incomplete prefix and a fully graded trajectory are three different results.
