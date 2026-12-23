# Interacting observer through 13 spins

`compact.py` grades undriven trajectories offline. The worker sees physical spin MPO cores only. For $N=2m+1$ the density observer stores $10^m$ complex entries. This exponential cost limits the observer. The projection and the endpoint formula are never candidate updates.

## Density and uncertainty

We use the coupled Taylor generator of [Study B](../study_b_prepared_siip/large/core.py) in the [exchange-invariant operator basis](../rank_controlled_siip/reference/basis.py). A vacuum-sector spin word is the discrete XOR derivative of its edge bits with zero endpoints. In each adjacent edge pair, the summed dissipator and Hamiltonian preserve the exchange-invariant $3\times3\oplus1$ operator algebra, as does the interaction between field sites. The bath flips both bits within one pair, so its exact action on the retained coordinates is multiplication by $1-q+qF$, with $F=\pm1$ the conjugation eigenvalue. The observer applies this factor at each map. After a half-mix on that pair, all later undriven updates on it have exactly zero change and loss. The driven protocol uses a separate spin observer.

Write $a=h\|\mathcal L\|_{\rm bound}$ on each of $s$ equal time intervals. The Hamiltonian commutator is skew-adjoint and each Hermitian jump contributes a negative semidefinite generator. Hilbert–Schmidt contraction in the integral remainder gives a Taylor error $b=a^{k+1}/(k+1)!$ at degree $k$. The telescoped error is at most $r=s b\exp((s-1)b)$ and remains bounded by $r$ after the random-unitary maps. Diagonalizing each Hermitian density block gives the global entropy and principal root. By the Powers–Størmer inequality, the signed-root distance uncertainty is bounded in exact arithmetic by

$$
\delta_{\rm ref}=\sqrt{2^m r+\eta_-},
$$

where $2^m$ converts Frobenius norm to trace norm on the reachable $4^m$-dimensional sector and $\eta_-$ is the measured negative spectral mass removed. The separate study guard $2\times10^{-6}$ covers numerical arithmetic empirically. It is not an interval proof.

For a map supported on the two flipped sites $S\subset W$, tracing over $S$ leaves the complementary state unchanged. Both entropy terms involving only the complement cancel in the before-minus-after CMI. Thus the loss equals the whole-state entropy gain minus the physical $W$ entropy gain. Widths 3 through 6 use the original clamped start. For the marginal alone we compress the initial density to a tensor train, measure its full reconstruction error $c$, and evolve one core per map. The same contraction bound carries $c$ through all later maps. [Study B continuity estimates](../study_b_prepared_siip/large/geometry.py) use trace norm error $2^m(r+c)+2\times10^{-10}$ for the marginal, plus the measured spectral clipping and normalization corrections. Each whole entropy gets a trace distance allowance $2^m r+4\times10^{-10}$. The small additive allowances are numerical safeguards.

## Signed physical norm

Let $P$ be the isometry from compressed operator coordinates to physical spins. Contract the two halves of an arbitrary candidate MPO inward, applying the adjoint pair basis transform to closed edge pairs. Joining across the middle physical spin gives $z=P^\dagger Y$. With the full spin MPO norm measured independently, and compact principal root $R$, the squared distance is

$$
\|Y-PR\|_F^2=\|z-R\|_F^2+\bigl(\|Y\|_F^2-\|z\|_F^2\bigr).
$$

The second term retains weight outside the observer basis. We floor only this nonnegative remainder at zero for roundoff and check its sign within $10^{-9}$. The observer never adjusts the candidate sign, norm or gauge. Physical export truncation affects the supplied input and is included in its measured raw error. No export is needed to grade later states.

## Reproduction

From the repository root, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.multilayer_scaling.compact_test
```

[Checks](compact_checks.json) compare both preparation times at $V=0.5$, through one original layer. The file's `initial_distance` measures a fresh export for the observer test. Production 9-site inputs come from the archived study. The independent Chebyshev expansion uses the same operator generator. At 9 and 11 sites a separate dense spin-sector observer checks all maps, physical marginals and principal roots. At 9 sites we also evaluate the four entropies of both CMIs, probe signed and complex MPOs outside the observer sector, and check repeated half mixing. For both endpoint targets we compare the sequential 9-site reference at all five depths to a direct full-spin bath at the target probability. Study B archived losses are checked where available. At 13 sites the comparison uses two propagators in the same compact algebra, without a full-spin diagonalization.

The maximum initial density discrepancy across these checks was $5.17\times10^{-16}$. The largest difference between a compact and a dense sector root was below $4.92\times10^{-8}$. The 9-site direct CMI discrepancies were below $1.5\times10^{-13}$ nats, and the endpoint checks differed by at most $3.69\times10^{-15}$ in density Frobenius norm. For 13 sites the final root discrepancy between propagators was below $2.34\times10^{-8}$ in both cases.
