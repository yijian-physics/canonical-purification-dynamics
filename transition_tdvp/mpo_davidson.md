# Davidson residual expansion for the force and the witness

Algorithm I stores the canonical-root candidate $X$ and a Hermitian witness factor $H$. At each midpoint stage it contracts $X^2$ and forms $R=\mathcal L(X^2)$ from the specified generator. It iteratively refines $F$ in the linear equation $S_X(F)=R$, where $S_C(V)=CV+VC$. The two-site TDVP projector and the converged or budget-limited force determine the state update. At the resulting fixed $X$, the witness Newton step uses the same linear solver with coefficient $H$ and source $X-H^2$. A damped witness update is accepted when the measured $\|X-HH^\dagger\|_F$ decreases after truncation.

## The expansion

For either equation write $r=R-S_C(V)$. The Davidson idea is to approximate the residual correction by dividing by the diagonal of the operator, then refit coefficients in a space of accumulated correction directions. Here the physical inverse problem has a prescribed right-hand side. All iterations minimize the residual of that linear Sylvester equation.

In the computational matrix-unit basis the diagonal is $J_{ij}=C_{ii}+C_{jj}$. The small-chain backend uses stabilized elementwise division by $J_{ij}$ and rank-revealing QR to remove the kernel–kernel gauge of a semidefinite $C$. The MPO backend constructs $D=\mathrm{diag}(C)$ by zeroing the two off-diagonal physical components of each core. Its Jacobi operator is $J(V)=DV+VD$. To approximate division using MPO products, the implementation applies a bounded-length polynomial to the residual,

$$
p_m(J)r=\sum_{k=0}^{m-1}(I-J/s)^k r, \qquad s\ge 2\max_i |D_{ii}|.
$$

A backwards triangle bound on diagonal cores and an independent Frobenius bound supply $s$. For positive $D$, the multiplier is $s[1-(1-d/s)^m]/d$ on a component of Jacobi value $d>0$, with limiting weight $m$ at zero. The common scale cancels on orthonormalizing. The physical Sylvester residual still uses the full $C$. Each expansion reorthogonalizes the new MPO twice and rounds to the work bond. A common-prefix QR sweep gives a small rectangular least-squares problem in the images of the basis vectors. After fitting and rounding, a fresh product and norm measure the actual residual. At fixed input, work, and generator bonds, the operations are polynomial in the chain length, bonds, restart size and iteration count. [MPO solver](davidson_mpo.py) · [Dense residual expansion](davidson.py)

In a singular system, preconditioning can inject a force in the kernel–kernel block even when $P_0 R P_0=0$. The optional range-preserving direction $S_C p_m(J)^2r$ stays in the range of the Sylvester operator before truncation. The unpreconditioned residual expansion is also available. Incompatibility or a finite iteration budget remains visible in the reported ambient residual.

## Three-model controls

Each coherent control starts at the product input and uses the common finite-chain rank-opening operation to reach its specified starting time. The SWSSB controls start directly in their prescribed mixed state. The analytic endpoint is used for scoring after the update. Examples below are four-site controls, with work bond 16, restart size 8, 40 iterations per solve and a relative tolerance of $10^{-7}$. The table gives the total iterations across the two force solves, the total across the witness linear solves, and the root error for the Jacobi run. Each root uses only the force. The witness history includes a status and residual for every Newton solve.

| Model and interval | Force iterations, raw / Jacobi | Witness iterations, raw / Jacobi | Jacobi root error |
|---|---:|---:|---:|
| SWSSB at $\alpha=0.44$, $0\to0.1$ | 11 / 8 | 11 / 6 | $1.05\times10^{-4}$ |
| S120, $0.4\to0.5$ | 17 / 13 | 29 / 23 | $2.12\times10^{-3}$ |
| Fermion, $0.4\to0.5$ | 16 / 54 | 24 / 160 | $2.09\times10^{-3}$ |

At the four-site fermion start $t=0.4$, the Frobenius norm of the plain-Jacobi force in the dark block was 0.00452. The range-preserving variant reduced that component to $6.9\times10^{-15}$ and both stage solves converged, with endpoint root error 0.00205. At the earlier start $t=0.02$ this variant reached the iteration limit on both forces. On four-site S120 at the same early start, ordinary Jacobi and raw residuals also reached the 40-iteration cap. The benchmark preserves such finite iterates and their diagnostics for comparison. [All 24 records](results/davidson_mpo.jsonl) · [Benchmark driver](davidson_mpo_check.py)

## Root-only MPO checkpoint

`physical_mpo.davidson_interval` advances `MPOCheckpoint(time, root, witness)`. Two calls to the generator use the represented root at the initial stage and the retracted midpoint, respectively. An unresolved smooth force returns the original checkpoint and both force audits. The diagnostic witness tolerance records the quality of the positivity estimate. The interval accepts a converged smooth force independently of the witness fit.

A model-specific `opening(checkpoint, rhs_mpo, dt, chi, stage_root, stage_time)` provider can inspect the support before either force solve. It returns `None` on a smooth stage. Upon a physical opening it returns the replacement endpoint root, a seeded witness, and diagnostics for the complete interval starting at the original checkpoint. An unresolved force residual alone does not identify a physical rank-opening event. Passing `opening=finite_chain_opening(model)` uses the finite-chain support check, local channel and witness seed shared with the benchmark driver. A positive stage probe also requires a resolved finite-channel rank increase from the actual checkpoint before a whole-interval replacement. A scalable MPO application needs an appropriate support test and opening direction for its generator. [Interval implementation](physical_mpo.py)

An eight-site test uses the closed single-walker sector of the SWSSB model at $\alpha=0$ with bond four. At step size 0.25 the two force solves took two iterations each. The measured root error was $3.36\times10^{-4}$ against the Fourier solution for the directed walker, and the witness distance was $7.28\times10^{-10}$. Both root and witness were initialized as bond-two MPOs. The test disables dense export and dense evolution throughout. [Run](results/physical_mpo.json) · [Tests](tests/test_physical_mpo.py)

```sh
VECLIB_MAXIMUM_THREADS=1 python3 -m transition_tdvp.davidson_mpo_check transition_tdvp/results/davidson_mpo.jsonl
VECLIB_MAXIMUM_THREADS=1 python3 -m transition_tdvp.physical_mpo_check transition_tdvp/results/physical_mpo.json
```
