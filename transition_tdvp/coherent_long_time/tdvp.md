# Physical-site root TDVP for S120 at late times

The state in this benchmark is a normalized, Hermitian paired-site MPO $X$. Its square supplies the Lindblad source. A single physical channel from the vacuum opens rank at the stated positive entrance time. Two-site Galerkin root forces then advance every smooth step until the stated horizon. The calculations and enclosures below apply at the entrance and actual stored endpoints. They do not resolve the interval between the vacuum and the entrance.

## Shifted Galerkin solve and exponential midpoint

Work in the on-site $X$-eigenbasis. Write $d_j=s_j-s'_j$ for its two Ising labels. With both interval boundary channels the physical generator on an arbitrary matrix is

$$
(\mathcal L A)_{ss'}=-E(s,s') A_{ss'},\qquad E=\sum_j d_j^2+\sum_{j=1}^{N-1}d_jd_{j+1}.
$$

Consequently $\Phi_h=\exp(h\mathcal L)$ is a Schur multiplier of MPO bond three. The transfer index remembers the previous local difference ($0,\pm2$). This works on any input, including the signed root and velocity remainders. The source before projection is $\mathcal L(X^2)$. Let $B$ be the real orthonormal two-site frame, $D=2^N$, and let $g$ lower-bound $\lambda_{\min}(\sqrt D X)$. Multiplying both sides of the Galerkin force equation by $\sqrt D/2$ centers its spectrum near one in the identity neighborhood. CG applies the original projected Sylvester operator via the existing frame contractions. Its scaled residual divided by $g$ bounds the precut velocity error. Radial removal and working-bond truncation follow. In recent receipts the latter has a separate discarded-norm allowance. The RHS is encoded directly from the untruncated MPO. A cheaper Hermitian working source initializes the frame and has no effect on the encoded exact RHS. This removed a false rejection from using the entire compressed-source Frobenius error as though it lay in the tangent space.

Denote the radial-removed Galerkin velocity by $F(X)$, put $G(X)=F(X)-\mathcal L X$, and let $R_\chi$ be Hermitian paired-site TT rounding and normalization. We use the following integrating-factor midpoint update:

$$
Y=R_\chi\!\left[\Phi_{h/2}\big(X+\tfrac h2G(X)\big)\right],\qquad
X'=R_\chi\!\left[\Phi_h X+h\Phi_{h/2}G(Y)\right].
$$

The unrounded formula is ordinary midpoint on the integrating-factor equation for $\dot X=\mathcal L X+G(X)$. It is second order for a smooth finite-dimensional vector field. There is no claim of uniform second order across rank changes, singular tangent frames or finite truncations. $\mathcal L X$ is the linear term in the ambient root dynamics about $I/\sqrt D$; the remainder restores the actual Galerkin velocity, including projection/radial effects. Treating rapid dephasing modes exponentially avoids the finite explicit stability interval of a plain midpoint step. The channel in this formula acts on *root variables* and the numerical physical density remains $X^2$.

## Opening, sign and global error

Apply $\Phi_{t_0}$ once to the physical product preparation. A compressed polynomial in its scaled density approximates the positive root. We compare a binomial series around identity to a Chebyshev interpolant of the square root on an upper spectral interval, using only local/MPO operations. The actual rounded opening is checked by its residual against that finite channel. Inaccurate small-time polynomials or sign enclosures can censor the opening. The independent S125 scorer is invoked after integration.

To prove the sign of the stored scaled root, bound the sum of its nonidentity Pauli coefficients in absolute value. The coefficients of $\sqrt D X$ multiplying *unit* Pauli strings are the ordinary isometric Pauli coordinates of the unit-Frobenius MPO $X$. Consequently the identity coefficient minus that sum lower-bounds its least eigenvalue. Our native contraction groups two or three adjacent sites, partitions strings by first and last nonidentity block, contracts the identity prefixes and suffixes exactly, and uses nonnegative absolute transfer matrices only between active blocks. There is no factor $\sqrt D$ in this norm estimate. In the fallback we bound the operator norm of $\sqrt D X/c-I$ at several scalar shifts by repeated squared MPOs, each with a charged TT truncation remainder. Failure to show positivity is inconclusive. These are exact-arithmetic formulas evaluated in binary64. Neither method encloses all floating-point roundoff.

For a time-dependent stored path, let $C_0=\sqrt D\|X_0^2-\Phi_{t_0}(\rho_\mathrm{vac})\|_F$ and

$$
C_j=C_{j-1}+\sqrt D\|X_j^2-\Phi_h(X_{j-1}^2)\|_F.
$$

This channel contracts Hilbert–Schmidt norm on all matrices, so $C_j$ bounds the global scaled density error even when forces, root polynomials and retractions are inexact. Every local channel starts at the incoming numerical square. For a physical root lower bound use the worst row sum of $D\rho(t)-I$. Each nonempty run of mismatched spins costs at least four in $E$. An alternating initial row attains that minimum simultaneously for every pattern. There are $\binom{N+1}{2k}$ patterns with $k$ runs. Gershgorin therefore yields

$$
g_\mathrm{phys}(t)=\sqrt{\max\{0,1-\sum_{k\ge1}\tbinom{N+1}{2k}e^{-4kt}\}} .
$$

For a sign-verified numerical lower bound $g_j>0$, the cross-Sylvester identity gives $\|X_j-\sqrt{\rho(t_j)}\|_F\le C_j/(g_j+g_\mathrm{phys})$. Small reported enclosures assume sufficiently accurate complex-QR, inner product and TT operations. Direct dense signed scores are used through eight sites here. For selected larger runs, independent S125 density-MPO contractions yield additional root-error upper bounds at common times.

**A sharper late-time ledger.** The physical diagonal is always $I/D$ in the jump eigenbasis. Off-diagonal Frobenius error contracts by $e^{-4h}$ because the least off-diagonal decay energy is four. Initialize $O_0=C_0$ and accumulate $O_j=e^{-4h}O_{j-1}+\delta_j$, where $\delta_j$ is the recorded full scaled local defect. The latter also bounds its off-diagonal projection. At a saved numerical root contract $A_j=\sqrt D\|\operatorname{diag}(X_j^2)-I/D\|_F$. Orthogonality of the two matrix blocks sharpens the bound to $\sqrt{A_j^2+O_j^2}/(g_j+g_\mathrm{phys})$. Persistent diagonal drift explains why simply damping the *entire* error ledger would be wrong. Furthermore, the physical root at any later $t_j+\tau$ lies within $e^{-4\tau}(\sqrt D\|\operatorname{offdiag}(X_j^2)\|_F+O_j)/(1+g_\mathrm{phys}(t_j))$ of the stationary root $I/\sqrt D$. The table records when this separate stationary readout can be made to $10^{-6}$. The actual Galerkin runs continued stepping to their stated terminal times. [Damped receipts](tdvp_results/damped.csv)

## Matched controls and limits

- For $N=6$, opening at 0.25 gives a state whose signed-root distance to the stationary root is **0.495**. With cap 12 and $h=0.025$ the genuine smooth trajectory reaches time 8, with independently measured peak error $4.65\times10^{-4}$ and endpoint error $3.60\times10^{-5}$. The undamped terminal upper bound is $5.47\times10^{-4}$. Its maximum checkpoint bound is 0.0218, dominated by a weak early gap. Thus the small independent peak error is stronger evidence than the available certificate for the whole path.
- For $N=8$, opening at 0.5 gives distance 0.229 to stationarity. Cap 8 and $h=0.05$ attain $T=8$, peak signed error $2.39\times10^{-4}$, endpoint $1.48\times10^{-5}$, terminal bound $3.91\times10^{-4}$. An earlier entrance at 0.25 can fail the sign check. For $N=12$ a cap-5 run from 1 to 16 has an all-checkpoint bound $3.01\times10^{-4}$. At $N=32$, cap 4 from 1.5 to 32 has all-checkpoint bound $2.42\times10^{-4}$ in the squared-power sign-control arm.
- A matched six-site control with $t_0=1.5$, cap 4, an exact projected source and $h=0.1$ gave plain midpoint peak error 0.1135 versus $1.46\times 10^{-6}$ for integrating-factor midpoint. Halving the plain step reduced its peak error to $1.11\times10^{-5}$. Lawson also leaves a stationary bias from diagonal truncation that the full generator does not erase. Lower memory footprint or a larger time horizon by itself is insufficient for certification.
- Larger successes after late openings need interpretation. The initial state can already be close to the stationary root. These runs establish the cost and accuracy of a physical-site Galerkin continuation; they do not establish a low bond for the highly mixed early entrance regime at the same size. The exact polynomial and symmetry reduction in the other coherent algorithms cover different representations and observation times.

**How far from stationary did the large runs start?** For the scaled density displacement $W=\sqrt D\|\rho(t_0)-I/D\|_F$ and worst row sum $M$ above, the signed distance of the *physical entrance state* from $I/\sqrt D$ lies in $[W/(1+\sqrt{1+M}),W/(1+g_{\rm phys})]$. The lower bound follows by applying the forward Sylvester map to the difference of the two roots. These offline diagnostics were calculated for every entrance in the summary.

| Sites | Smooth interval | Root cap | Distance to stationary at entrance | Largest post-opening CP bound | Endpoint independent S125 upper |
|---:|---|---:|---|---:|---:|
| 32 | 1.5–32 | 4 | [0.00749, 0.01952] | $2.23\times10^{-4}$ | $2.57\times10^{-6}$ |
| 64 | 2–32 | 3 | [0.001614, 0.002558] | $1.23\times10^{-5}$ | $9.13\times10^{-15}$ |
| 128 | 3.5–32 | 3 | $[6.615,6.638]\times10^{-6}$ | $7.05\times10^{-12}$ | $2.17\times10^{-14}$ |

These three trajectories used actual Galerkin force stages and the Pauli sign bound throughout. The 64-site case took about 60 s for the 60 accepted steps, opening and cumulative certificate. The 128-site case took about 107 s for 57 steps and already lay within $10^{-5}$ of stationarity on entrance. The 128-site start at 2 and the 64-site start at 1.5 failed the sign check. The S125 column is an independently evaluated inequality in floating point. At the $10^{-14}$ scale, intermediate arithmetic can dominate the reported value. The conserved diagonal and damped defect ledger separately establish the accuracy of selecting a stationary root for future readout; that option was unused in the measured integrations.

![Physical-site Galerkin scores and defect bounds](tdvp_results/physical_site_tdvp.png)

Across all 69 exploratory and matched-control cases, 41 attained their requested endpoint and 28 were censored. The archives contain 4,429 accepted smooth steps, 2,818 independent small-chain signed-root comparisons and 68 S125 scaled-density comparisons. The largest positive excess over the corresponding original error ledger was zero for signed roots and $2.17\times10^{-16}$ for density comparisons. Endpoint roots are retained for 20 cases. [Checkpoint audit](tdvp_results/audit.json)

[Every case and cost](tdvp_results/summary.csv) · [Checkpoint receipts and saved roots](tdvp_results) · [Evolution](tdvp.py) · [Coverage tests](tdvp_test.py)

From the repository root, set one BLAS thread and run the following. The source and sign controls that led to the current stable implementation are preserved. Historical files without method suffixes used plain midpoint, compressed-source allowances and the original unit-centered sign bound. Later staged files without the Pauli suffix used the squared-power sign test. The current driver defaults to the Pauli test with a squared-power fallback; old modes remain selectable via a JSON Run configuration.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.coherent_long_time
python3 -m pytest -q transition_tdvp/coherent_long_time/tdvp_test.py
python3 -m "$m.tdvp_run" small entrance controls early --workers 2
python3 -m "$m.tdvp_run" large refinement extended pauli_large large_early --workers 2
python3 -m "$m.tdvp_summary"
~~~
