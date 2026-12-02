# Independent physical-site signed-root observers

The numerical object passed to an observer is the actual paired-site root. Every comparison uses the Frobenius distance to the positive principal square root with its absolute sign retained. Both physical solvers archive their roots before these observers run. No overlap, exact density, future root or accuracy score is used in a force stage, opening decision or retraction. The public scorer accepts a root with local paired index $2i+j$ in either the spin $Z$ or the spin $X$ basis. [Scoring API](observers.py)

## Exact small-system targets

For the open fermion chain we construct the exterior powers of the one-particle basis transformation, using the known vacuum preparation, and take the square root of the product of mode probabilities with an exactly empty dark orbital. For the spin chain, the exact $X$-basis kernel $2^N\rho$ factors over its commuting bond and endpoint jumps. At a site feature with integer values $i=0,1,2$, the local Gram matrix has entries $q^{(i-j)^2}$ where $q=e^{-2t}$. Its lower Cholesky rows are $(1,0,0)$, $(q,s,0)$, and $(q^4,q s(1+q^2),s\sqrt{1-q^4})$, with $s=\sqrt{1-q^2}$. Endpoint features use the first two rows and columns. The implementation computes the small factors using `expm1`.

From the uniform one-column vacuum factor, multiply its rows by each feature column, concatenate the resulting factors, and remove right isometries using QR. The final left singular vectors and singular values give the positive principal root directly. This independent construction resolves occupied root amplitudes below the square-root-of-machine-epsilon scale. A one-spin test resolves a population of order $10^{-20}$. The construction uses exponential memory in chain size and is confined to offline scoring. The N≤10 entries use the direct numerical Frobenius distance, including all computational sectors. [Independent Lindblad, sign and small-weight tests](tests/test_observers.py)

## Tensor-network intervals

For a spinless pump root beyond the dense cutoff, a Gaussian Slater state on doubled sites provides a spatial reference of chosen bond. Projecting its left Schmidt spaces supplies an upper estimate $r$ on reference truncation error. If $d$ is its actual MPO distance to the stored numerical root, the signed distance lies in $[\max(0,d-r),d+r]$ in exact arithmetic. The numerical Schmidt spectra, orbital arithmetic and final contractions use binary64. [Physical pump reference](../coherent_long_time/pump_schmidt.py)

For S120, exact spectral-moment bounds yield a normalized polynomial in the finite channel and an outward interval for its tensor approximation. The same triangle inequality compares it with an arbitrary physical-site root. The initial transient can admit a stronger independent estimate from the subspace $P$ of strings with a bounded number of flipped computational spins. The finite channel's three-state physical MPO yields all entries of $P\rho P$. A saturating flip count contracts $p_{\rm out}=\mathrm{Tr}[(1-P)\rho]$ directly. The reference is $\sqrt{P\rho P}$ embedded in the full Hilbert space. Applying the Hilbert–Schmidt Lipschitz inequality for the Hermitian absolute value to the Hermitian dilations of $A=\sqrt\rho$ and $B=\sqrt\rho P$ gives

$$
\|\sqrt\rho-\sqrt{P\rho P}\|_F \le \sqrt 2\,\|A-B\|_F=\sqrt{2p_{\rm out}}.
$$

The spectator block of the dilation produces the factor $\sqrt 2$. For Hermitian matrices the scalar Lipschitz inequality follows by expanding in their two eigenbases. The retained spin-flip shells are complete, and their total count is capped independently of $2^N$. The finite contraction of the numerical root outside these shells uses a difference of squared norms. The scorer reports the reference radius and accounts for the cancellation scale separately. [Sector and moment estimates](observers.py)

The optional square-residual check takes $\delta=\|X^2-\rho\|_F$ and $H=(X+X^\dagger)/2$. Write $\eta=\|X-H\|_F$ and $d=2^N$. The quantity $\Gamma=\sqrt d (\delta+2\|X\|_F\eta)$ bounds $\sqrt d\|H^2-\rho\|_F$. A blockwise lower bound $g$ on $\sqrt d H$ bounds $\|H_-\|_F$ by $\max(0,-g)$. Powers–Størmer on $|H|$ gives $\|H-\sqrt\rho\|_F\le\sqrt{\Gamma}+2\|H_-\|_F$. If the lower bounds for the two scaled square roots sum to a positive value, their cross-Sylvester map supplies the second upper bound, $\Gamma/(g+g_{\rm phys})$. The anti-Hermitian part adds in quadrature. This accounts for indefinite input, including a completely reversed branch with identical square. Scaled residuals and sign bounds use ordinary floating contractions; a small density residual alone cannot resolve the square-root sign.

## Quantitative scores beyond ten sites

The S120 density is invariant under complementing all $X$-basis bits and reversing site order. Their four real characters block-diagonalize the physical density. The orbit functions have amplitudes $\pm1/\sqrt{|\mathcal O|}$ on each compatible orbit. For representatives $a,b$, the character-$\chi$ matrix element equals

$$
\frac{\sqrt{|\mathcal O_a||\mathcal O_b|}}4
\sum_{g\in G}\chi(g)\rho_{a,gb}.
$$

Each small dense block gives a principal root. Tiled reconstruction in the full physical basis measures the difference to the actual product of the evolved block tensors, including an incomplete final block, arbitrary phases and complex entries. No symmetry assumption is imposed on that numerical state. If $\delta$ is the Frobenius residual of the reconstructed density in the spectral blocks, $2^{N/4}\sqrt\delta$ is a real-arithmetic reference error bound by Powers–Størmer. A positive lower spectral gap of the physical target sometimes sharpens this bound. The computation uses numerical eigensystems, binary64 and their observed residuals. It is a bounded finite-size observer, with exponential cost. [Symmetry-reduced scoring](observer_symmetry.py) · [Twelve-site measured distances](results/observer_size12.csv)

On twelve sites the width-4 product trajectory had signed distance 0.02816 at the opening, peaked at 0.21512 on the sampled grid at $t=0.125$, fell to $3.191\times10^{-4}$ at $t=2$ and reached $2.329\times10^{-7}$ at $t=32$. Widths 2, 6 and 8 had sampled peaks 0.32810, 0.15329 and 0.15266, all at $t=0.125$. The width-8 trial contains an eight-site block and a four-site remainder. Increasing width suppresses the early product-cut error but can expose a larger time-discretization floor after the correlations decay.

From the repository root, once the block TDVP roots have been generated, run the following command to reproduce the twelve-site table.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m transition_tdvp.vacuum_spatial_tdvp.observer_symmetry --sites 12 --times 0.0009765625 0.015625 0.0625 0.125 0.25 0.5 1 2 4 8 32 --widths 1 2 3 4 6 8
python3 -m pytest -q transition_tdvp/vacuum_spatial_tdvp/tests/test_observers.py
~~~

## Independent checks on connected spatial trajectories

A five-site physical marginal provides an additional lower bound for the S120 runs at 16, 24 and 32 sites. Regard the actual stored $X$ as a possibly unnormalized purification of $XX^\dagger$. For any window $W$ and the root fidelity $F(\rho_W,\sigma_W)=\|\sqrt{\rho_W}\sqrt{\sigma_W}\|_1$, monotonicity under partial trace and Uhlmann's variational formula give
$$
\|X-\sqrt\rho\|_F^2\ge 1+\|X\|_F^2-2 F(\rho_W,\mathrm{Tr}_{\bar W}XX^\dagger).
$$
Exact partial-trace contractions of the stored numerical tensors supply the second argument. S120 gives the same physical finite-interval target for every spatial position. The maximum over all length-five windows respects a single target state. This lower bound also works for indefinite, non-Hermitian and unnormalized numerical inputs. The recorded intervals intersect this information with the sector, moment and density-residual estimates above. On the 32-site balanced bond-3 path the five-site witness already forces a signed error of at least 0.08803 at $t=0.125$. The terminal upper estimate is $3.75\times10^{-15}$ at $t=32$, at binary64 resolution. On the matched unbalanced path the terminal error stays near 0.12819. [Larger connected-chain intervals](results/observer_connected_intervals.csv) · [Window implementation](observer_connected.py)

For the connected, unbalanced 12-site bond-4 trajectory, the direct signed error was 0.01976 at $t=0.015625$, 0.01383 at $t=0.125$, 0.004152 at $t=1$ and 0.004128 at $t=8$. The matched retraction enforcing the physical diagonal invariant gave 0.01955, 0.01313, 0.0004217 and $2.45\times10^{-14}$ respectively. Its result at time eight is at the binary64 resolution of the computation. The opening and early transient remain sensitive to the finite bond. [Unbalanced physical root](results/observer_connected_tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2.csv) · [Matched invariant-preserving retraction](results/observer_connected_tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2_2_24_0_1.csv)

A second direct spin audit uses 14 sites and four numerical block widths. At $t=0.125$ the full signed distances for widths 2, 4, 6 and 8 were 0.35927, 0.26009, 0.21206 and 0.15345, with spectral reference allowance $3.26\times10^{-7}$. At $t=0.5$ they were 0.15564, 0.11810, 0.09642 and 0.07140. A bounded low-flip sector at the opening and low-degree moment roots at times 2 and 8 supplied narrower, less expensive comparisons at those checkpoints. [Direct 14-site scores](results/observer_size14.csv) · [Opening and late intervals](results/observer_product_intervals14.csv)

For the 12-site pump audit, an exterior-power recurrence computes all minors by Laplace expansion of the last row. It uses a work matrix the size of one particle sector. In its computational-site basis the ideal pump root has one block per particle number. The observer subtracts each reference block from the full numerical matrix, retaining the off-sector entries of the numerical root in the Frobenius score. All 15 time-stamped roots agreed with their independently evaluated spatial reference intervals within $10^{-12}$. At bond 8 the six-iteration trajectory had signed error 0.07486 at $t=1$ and 0.26520 at $t=16$. The separate four-iteration trajectory with trust factor 0.25 reached 0.40001 at $t=64$. [Pump signed scores](results/observer_pump_dense12.csv) · [Exterior-power observer](observer_pump_dense.py)

~~~sh
m=transition_tdvp.vacuum_spatial_tdvp
p=transition_tdvp/vacuum_spatial_tdvp/results
python3 -m "$m.observer_symmetry" --sites 14 --times .125 .5 --widths 2 4 6 8
python3 -m "$m.observer_product" --sites 14 --times .0009765625 2 8
python3 -m "$m.observer_symmetry" --sites 12 --times .015625 .125 .5 1 2 8 --connected "$p"/spin/connected/tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2.npz
python3 -m "$m.observer_symmetry" --sites 12 --times .015625 .125 .5 1 2 8 --connected "$p"/spin/connected/tn_12_4_1p5_8p0_0p005_0p0001_0p0009765625_2_2_24_0_1.npz
python3 -m "$m.observer_connected" "$p"/spin/connected/tn_16_4_1p5_*npz "$p"/spin/connected/tn_24_3_1p5_*npz "$p"/spin/connected/tn_32_3_1p5_*npz
python3 -m "$m.observer_pump_dense" --sites 12 "$p"/pump/n12*.npz
~~~
