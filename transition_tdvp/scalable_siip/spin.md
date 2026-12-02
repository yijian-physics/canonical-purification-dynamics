# S120 on bounded physical-site tensors

The numerical state is the Frobenius-normalized Hermitian MPO \(X\) in the common \(X\)-eigenbasis of the jumps. It starts from the polarized pure product at \(t=0\). Both end jumps and all \(N-1\) bond jumps \(J_j=\sigma_j^x+\sigma_{j+1}^x\) enter the original physical clock. The source is formed anew from \(X^2\) at each smooth stage.

## Positive opening with a fixed spatial window

For a contiguous block of \(b\) sites the finite-time physical channel on the product has matrix
\[
R_b(s,s')=2^{-b}\exp\{-h[d_1^2+d_b^2+\sum_{j<b}(d_j+d_{j+1})^2]/2\},
\qquad d_j=s_j-s'_j,\quad s_j,s'_j\in\{-1,1\}.
\]
Tracing out neighbors in the commuting random-unitary channel leaves the two independent edge noises. This holds for the interior blocks too. We diagonalize only \(R_b\) and \(R_{b-1}\) with \(b\le5\) fixed. Initialize \(H=R_b^{1/4}\). Appending a site multiplies \(H\otimes I\) on the right by
\[
(R_{b-1}^{-1/4}\otimes I)R_b^{1/4}
\]
on the trailing window, with a relative pseudoinverse floor of \(10^{-15}\). A trailing TT-SVD limits the factor bond. The product exactly assembles independent one-site factors. Overlapping noncommuting powers approximate the physical root on correlated chains. When the chain fits in a window this becomes a finite-block exact channel opening before numerical cuts. No approximation from that special case is extrapolated to large chains.

An optional congruence resolves the leading collective rank opening. In the polarized basis let \(P\) select exactly one flipped spin. From the incoming vacuum compute \(C=P\Phi_h(X_0^2)P\) with the physical channel MPO. Compute \(A=P(HH^\dagger/\|HH^\dagger\|_F)P\) from the trial factor. Each projected matrix is \(N\times N\) and assembled with moving prefix/suffix contractions. Apply \(I-P+P C^{1/4}A^{-1/2}P\) to the factor. When the inverses and MPOs are resolved this sets the single-flip block proportional to \(C^{1/2}\) before final normalization. The physical square root can couple this block to higher odd sectors. Implement the correction as a sum of one-excitation dyads applied to the factor with a fixed cut. The final positive trial is its normalized Gram matrix \(G\), and the actual stored \(X\) is the normalized Hermitian compression of \(G\). The opening records \(\|X-G\|_F\), an upper bound on its negative part. The online global gate charges the full physical opening error, including correlations omitted by either approximation.

The window sweep costs \(O(N)\) at fixed factor cap and window. The optional collective correction costs \(O(N^3)\) time and \(O(N^2)\) additional storage at fixed bonds. It can be ablated. At eight sites, \(h=2^{-10}\), state/factor bonds 10 and window three, the correction changed the directly measured opening error from 0.00688 to 0.000802. At \(h=2^{-14}\) the corresponding errors were 0.00172 and 0.0000541. [Opening](spin_open.py)

## Smooth evolution

Form \(b=B^\dagger \mathcal L(X^2)\) and apply \(Kv=B^\dagger\{X,Bv\}\) by two contraction sweeps. \(B\) is the real Hermitian two-site frame before the radial removal. No Hilbert-space index is materialized in either operation. A fixed stored rank \(\chi\) gives at most \(16N\chi^2\) trial coordinates. At small sizes the physical frame can naturally span the full space, while the code and caps remain the same.

The optimized solve uses right-preconditioned Arnoldi on \(K\). For the generated columns \(Z\) and a transported starting vector \(v_0\), solve
\[
\min_y \|K(v_0+Zy)-b\|_2^2+\mu^2\|v_0+Zy\|_2^2.
\]
The Hessenberg matrix supplies the first residual and a thin QR of \(Z\) supplies the Euclidean penalty. The physical penalty \(\mu=2^{-N/2}\,\text{damping}\) uses the numerical parameter in each receipt. The metric changes which directions are generated. Finite Krylov work or positive damping can bias the undamped velocity. A singular stage only minimizes the objective in the reached subspace. Stage receipts quantify the original coordinate residual after subtracting the radial component and limiting the force bond. The full audit also computes the physical residual norm. In a gated run the optional cheaper audit contracts the original projected residual directly on the postcut physical force, while the separate finite-channel gate still inspects the stored endpoint. The independent control uses MINRES on a symmetric doubled operator for the same regularized objective. The doubled system is nonsingular for \(\mu>0\), including when \(K\) has negative eigenvalues. The occupied-state counter metric is a bounded-bond Schur multiplier from the on-site spectra of the current numerical root square. The solver contains no dense spectral branch. The Krylov vectors use \(O(kN\chi^2)\) storage for fixed iteration count \(k\). The small least-squares QR takes \(O(N\chi^2 k^2)\) work, in addition to the bounded-rank MPO contractions. [Time step and force](spin.py) · [Projected Arnoldi](spin_krylov.py)

A Lawson Euler, midpoint or fourth-order step integrates in \(\sqrt{t}\) using the exactly contractible Schur channel for the linear part. A bounded diagonal congruence restores the conserved jump-basis diagonal when this reduces its defect. Late larger steps depend on the numerical off-diagonal norm. There is no independent density state. The optional early prior scales each current physical coefficient by an estimate of \(\max(n_{\rm out},n_{\rm in})/(2t)\) in the polarization basis. An exact total-count and bounded modular difference counter implement this leading-excitation estimate. A configured trust radius limits corrections to this prior and changes the realized approximate force. In the small accurate runs the counter metric and sufficiently resolved force already suffice. In the very short large-size trials the prior improves stability at a small iteration budget. [Prior](spin_predict.py)

## Accuracy, spatial floors and overhead

The two four-site \(T=32\) runs at cap/work \(8/16\), window three and fourth order gave every-step peaks \(4.27\times10^{-4}\) and \(4.30\times10^{-4}\) on mesh multipliers 1 and 0.65. At \(t=1/8\) the best single-cut lower bound and the TT-SVD error were \(4.14\times10^{-4}\). The six-site cap/work \(8/16\) pair completed \(T=32\) with peaks 0.001334 and 0.001349. Its \(t=1/8\) floor was 0.000883 and the achievable error 0.001290. At six sites, cap/work \(16/32\) and window four, both meshes through \(T=32\) achieved \(6.315\times10^{-5}\) at every accepted endpoint. On the eight-site cap/work \(8/16\) pair through \(t=1/8\), checkpoint peaks were 0.002311 and 0.002326, compared with the common endpoint Schmidt floor 0.001254 and TT-SVD error 0.002207. The lower bond six made a longer eight-site accuracy test affordable. With native order-two Lawson steps, 48 Arnoldi directions and counter metric, both meshes reached 32. Direct independent signed errors at every endpoint peaked at 0.0070111 on the 53-step mesh and 0.0074503 on the 74-step mesh. The latter occurred at time 0.14627, between designated output times. Its checkpoint-only peak was 0.0071739. Both terminal errors were below $2\times10^{-14}$. A single-cut floor is a necessary lower bound. A particular compression supplies an achievable upper value.

At six sites through \(1/8\), a matched order-two native Arnoldi solve at cap/work \(8/16\) and 48 iterations gave peak 0.626 with the product metric and 0.00138 with the occupation counter. At four sites, fixed doubled-MINRES tests with identity, Jacobi, product and counter gave peaks 0.134, 0.532, 0.00278 and 0.000890. Replacing doubled MINRES with Arnoldi using the same counter opportunity generally reduced the number of underlying contractions per basis vector. The Arnoldi four-site pair in this pilot differs in some other numerical parameters, so its timing is not an isolated solver speedup.

At fixed cap/work \(4/8\), iteration budget 12, window three and doubled MINRES, the common \(1/256\) horizon took 0.48, 1.06, 2.08, 3.68, 8.23 and 15.0 s for 4, 6, 8, 16, 32 and 64 sites on the shared host. These are individual end-to-end evolution timings. The 64-site signed-error lower bound was already 0.141. This demonstrates executable scaling at fixed settings and also exposes the accuracy lost on that grid. At large size the independent one-flip reference gives separate necessary and achievable estimates. Its omission radius \(\sqrt{2p_{\rm omitted}}\) can exceed the Schmidt tail at the chosen cap. Those zero lower bounds leave the intrinsic rank unresolved. [All trajectories](results/spin/summary.csv) · [Independent reference compression](results/spin/representation.csv)

The strict partial-shell tests use a budgeted finite channel on the incoming numerical square or the initial anchor. The fixed maximum parity block size is 128, with state/work caps 5/10, factor cap six and width three. The 16-site target \(10^{-3}\) closed through \(2^{-16}\) with three or four smooth steps after the opening, on different time grids. The worst endpoint bounds were 0.0002371 and 0.0002359. The selected shells covered only part of the many-body space. At 32 and 64 sites the lean variant passed on each of two grids through times $2^{-18}$ and $2^{-19}$, respectively. The worst of the two respective signed endpoint maxima were 0.0006343 and 0.0008232. On a shared fixed horizon $2^{-16}$, the 32- and 64-site runs passed a $10^{-2}$ gate with maxima 0.002093 and 0.004271. These size-dependent short horizons establish finite early-time controls.

At 32 sites, $T=2^{-18}$, a six-direction projected Arnoldi solve with the current-root excitation prior, the single-flip opening correction, first-order Lawson steps, and no diagonal balancing passed the $10^{-3}$ gate. Adding the full-space force audit gave exactly the same maximum bound, 0.00061413. Restoring balancing or midpoint steps separately gave 0.0006090 and 0.0006559. Removing the prior or the one-flip correction at otherwise fixed settings exhausted retries at $1.346\times10^{-6}$ and $1.738\times10^{-6}$. This isolates a sufficient component set for that test. A different solve budget, mesh or opening can change which components pay for themselves. Floating-point evaluations implement exact-arithmetic inequalities for stored endpoints. The loss of accuracy at larger sites and appreciable times remains visible in the separate ungated trials. [Large-site controller experiments](spin_large_guard.py)

## Reproduction

From the repository root use one BLAS thread per process. Each practical journal includes its full configuration and per-stage solve, time and score receipts. Small systems through six sites, the eight-site `path` series and the early large-size series use every stored state. Other large trajectories report the designated observation grid and the final attained state. Benchmark scoring runs outside the update and never feeds the physical solver.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.scalable_siip
python3 -m pytest -q transition_tdvp/scalable_siip/spin_test.py
for g in pilot scaling primary ablate arnoldi refined prior frontier early path; do
  python3 -m "$m.spin_study" "$g" --workers 2
done
python3 -m "$m.spin_study" aggregate
python3 -m "$m.spin_large_guard" --workers 2
python3 -m "$m.spin_large_guard" --workers 2 --lean
python3 -m "$m.spin_large_guard" --workers 2 --ablate
python3 -m "$m.spin_representation"
python3 -m "$m.spin_open_study"
python3 -m "$m.spin_verify"
~~~

To replay a stored custom trajectory, pass its JSON configuration to the `custom` group with `--config` and a fresh `--tag`. Each advance can instead be called as a pure proposal with `spin.step(x,t,h,cfg,prior)`. The streaming driver retains only the current state and prior. Benchmark observers and saved representative states have separate storage costs. The implementation caps \(N\) at 512 to keep explicit binary64 normalization factors in range. An untruncated product also stops at the inherited 256-bond or QR-panel memory ceiling. Fixed caps and bounded windows define the polynomial cost regime. Increasing caps, Krylov work or certificate resolution to reach a global target can change that cost significantly.

The model receipt verifies 65 practical cases, 52 completed horizons and 17 additional online partial-shell guard cases. It reconciles 6,916 force stages and 2,674 offline scores, checks 404 saved tensor roots and re-scores 30 small-system endpoints. [Verification receipt](results/spin/verification.json) · [Partial-shell cases](results/spin/partial_guards.csv) · [Opening ablations](results/spin/openings.csv)
