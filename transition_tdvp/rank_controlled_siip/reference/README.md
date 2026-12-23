# Independent reference and rank diagnostics

The A inputs are interacting spin trajectories at $V=0.5$. All reference calculations are offline. No numerical solution, symmetry reduction, rank table or error bound from this directory is passed to the integrator. The inequalities below hold in exact arithmetic. As in the reviewed protocol we apply a separate $2\times10^{-6}$ numerical guard. The computations use double precision without interval arithmetic.

## What the state and velocity require

The [matched-clock scan](data/ranks.csv) uses the sparse physical exponential on the reachable support, followed by a principal root and a Sylvester inverse for the physical derivative. It recomputes 36 A clocks on 5, 7 and 9 spins. The comparison ranks are from the reviewed scaling solver's [archived trajectories](../../scaling_adaptive_siip/cross_candidate). The table shows a necessary maximum bond from the worst Schmidt cut and the smallest tested cap with a passing normalized TT-SVD. Velocity uses a relative 1% error.

| Sites | Time | State necessary / tested | Velocity necessary / tested | Stored by reviewed solver |
|---:|---:|---:|---:|---:|
| 7 | 1.2 | 28 / 32 | 37 / 40 | 40 |
| 9 | 0.01 | 3 / 4 | 5 / 5 | 9 |
| 9 | 0.2 | 5 / 6 | 12 / 16 | 67 |
| 9 | $\ln 2$ | 17 / 24 | 33 / 40 | 80 |
| 9 | 1.2 | 31 / 36 | 60 / 72 | 80 |

The [216 cut records](data/cuts.csv.gz) give the absolute Frobenius tail after keeping the largest singular values of the unit-norm object at each bipartition. Any MPO of the specified bond has at least this much error. The [513 actual TT-SVD tests](data/grid.csv) use successive left-to-right truncations and restore normalization. These give sufficient caps for the individual snapshots. The scan does not bound the ranks needed for stable integration. The largest relative derivative equation residual is below $10^{-11}$, using the [reviewed numerical support convention](../../scaling_adaptive_siip/cross_static.py). At nine sites and 1.2, cap 40 gives 0.58178% state error and 3.19024% relative velocity error. There is both substantial early numerical overhead and genuine growth in the physical motion.

## Regrading the archived cap experiment

The [archived comparison](../../adaptive_spatial_siip/rank_data/matched.csv) and [prefix observer](../../scaling_adaptive_siip/prefix.py) use the same ordered XX rotations, diagonal half-step and independent flip probabilities. The earlier observer applies one gate per edge. The second groups the same probabilities in adjacent edge pairs. At zero completed baths the pair probabilities factor, and on an open path different edge subsets give distinct basis words. Before reusing each raw distance [the check](verify.py) reconstructs both physical roots. The maximum difference is $3.26\times10^{-15}$.

[Regraded data](data/archived.csv) at $t=0.024736842105263158$ give a common prefix radius of 0.319786% before the numerical guard. The elapsed times are archived single measurements of the older adaptive solver.

| Cap | Stored | Raw | Guarded bound | Archived seconds |
|---:|---:|---:|---:|---:|
| 8 | 8 | 0.43954% | 0.75953% | 4.91 |
| 16 | 16 | 0.43361% | 0.75360% | 28.89 |
| 80 | 25 | 0.39537% | 0.71535% | 51.80 |

## New independent density calculation

For $N=2m+1$, the observer alone uses the isometry mapping $2m$ edge bits $x$ to the physical word $x\oplus(x\ll1)$. XX flips become independent bit flips. The field on odd zero-based site $2j+1$ reads the product of the two corresponding Z values. Each intercell interaction couples adjacent products. Swapping the two bits of any pair preserves the generator and the initial condition. The [cell basis](basis.py) thus retains the $3\times3$ exchange-even block and the one-dimensional odd block, ten orthonormal operator coordinates per cell. Both blocks contribute to the signed comparison. Export by the physical isometry keeps the full norm of the submitted MPO, including leakage outside this support.

Write $\mathcal L$ for the coupled density generator. Hamiltonian commutation is skew-adjoint and the dissipator is a sum of self-adjoint negative semidefinite terms, so the semigroup contracts the Frobenius norm. Each intercell commutator has norm at most one. For $a=t(m\|\mathcal L_{\rm cell}\|_2+m-1)$, the integral remainder after degree $k$ is bounded by $a^{k+1}/(k+1)!$ on a unit input. The vacuum density has unit norm.

* Through 11 spins, [dense Taylor propagation](__init__.py) subdivides the time interval until each substep has $a\le3$. If the substep remainder is $d$, then $s$ steps cost at most $sd(1+d)^{s-1}$ by telescoping. Each bath is a random unitary mixture and preserves this allowance. After Hermitian projection, any negative mass removed from the reference alone is charged in trace norm. The square-root inequality $\|\sqrt P-\sqrt Q\|_F^2\le\|P-Q\|_1$ for positive matrices converts the density error to a root error. We use $\|E\|_1\le2^m\|E\|_F$ on this physical support. The actual TT-SVD export error is measured and added.
* For 17 spins and $0.04<t\le0.2$ on A, [Horner evaluation](coupled.py) contracts each full-generator polynomial stage as a tensor train. With vacuum $\rho_0$, one stage maps $Y$ to $\rho_0+(t/j)\mathcal L Y$. The error budget propagates as $e\leftarrow(a/j)e+\ell_j$, where $\ell_j$ is the norm of the orthogonal TT-SVD discards after exact right orthogonalization. Add the polynomial remainder to obtain $\epsilon_\rho$. No physical coupling is omitted.
* For longer chains at the original early checkpoints, [the original radius](../../scaling_adaptive_siip/reference.md) remains in force through $0.024736842105263158$. [The sharpened short-time argument](short.md) covers subsequent split comparisons, with credit only while the bound resolves the threshold.

The [direct comparisons](data/small.csv) cover 72 full-space principal roots, including all completed bath prefixes at six times through 1.2. Maximum disagreement is $2.59\times10^{-8}$. Additional tests cover partial exposures and negative submitted roots. The [17-site refinement table](data/taylor.csv) uses Taylor budgets $10^{-7},10^{-11},10^{-13}$ and per-cut tolerances $10^{-10},10^{-13},10^{-14}$. At 0.2, successive Frobenius changes in the density were $3.03\times10^{-9}$ and $2.41\times10^{-12}$. The main calculation used degree 40 and density bond 84. The bound uses the truncation ledger and polynomial remainder independently of the agreement between these runs.

### Converting a density check into a signed root check

An [extrapolation from short chains](fit.py) proposes a root $Z$ and a fourth root $W$. Their generation may be inaccurate, so they enter only through measured residuals. Let $A$ be the 17-site Taylor density. In the cell coordinates evaluate both products $ZZ^\dagger$ and $WW^\dagger$ explicitly. Put $s=\|Z-WW^\dagger\|_F$, $d=\|ZZ^\dagger-A\|_F$. Then

$$
\|Z-\sqrt{\rho}\|_F \le
(1+\sqrt2)s+\sqrt{2^m(d+\epsilon_\rho)} .
$$

To see the sign term, apply the Hilbert–Schmidt Lipschitz bound for absolute value to the Hermitian dilation with off-diagonal blocks $Z,Z^\dagger$ and the same dilation of $WW^\dagger$. This bound follows by expanding in both eigenbases and using $||x|-|y||\le|x-y|$. The upper diagonal block of the first absolute value is $\sqrt{ZZ^\dagger}$. Its difference from $WW^\dagger$ is at most $\sqrt2 s$. The triangle inequality and the positive square-root inequality give the displayed formula. This charges sign defects even if squaring alone would hide them.

### Refining ambiguous late endpoints

After the main radius left the final measurements in both original cap runs unresolved, [the supplementary calculation](sharper.py) increased the proposed root cap from 16 to 20 and used the tight density settings. For the recompressed residual $E\simeq A-ZZ^\dagger$ and any positive product matrix $G=\bigotimes_j G_j$ of trace one,

$$
\|E\|_1\le\|G^{1/2}\|_F\|G^{-1/2}E\|_F=\|G^{-1/2}E\|_F .
$$

Two coordinate sweeps choose each local weight proportional to the square root of the weighted row marginal, mixed with 3% uniform weight to stay invertible. Any such weights suffice for the inequality. The final weighted norm replaces $256d$ in the previous bound. Charge another $256\ell$ under the radical for the residual TT truncation of norm $\ell$. This extra observation never changes a solver state.

[Fresh fixed-cap endpoints](data/endpoints.csv) from the reviewed scaling solver are matched by timestamp and submitted tensor digest. The intervals subtract and add both the analytical radius and the numerical guard. The last two rows came from extending the cap-8 run with the same common endpoint hash. The supplementary calculation applies the same refinement to all four rows. The main [precision ledger](../precision.py) applies it only when the coarse interval straddles 1%, so the final cap-8 state there uses the looser interval and has the same loss decision.

| Cap | Time | Raw | Radius | Guarded interval | Decision |
|---:|---:|---:|---:|---:|---|
| 8 | 0.110818 | 0.93679% | 0.02962% | 0.90697%–0.96661% | Pass |
| 16 | 0.124362 | 1.05941% | 0.03375% | 1.02546%–1.09336% | Loss |
| 8 | 0.133114 | 1.14460% | 0.03707% | 1.10733%–1.18187% | Loss |
| 8 | 0.166557 | 1.50884% | 0.09154% | 1.41710%–1.60058% | Loss |

The first observed loss at cap 8 occurs at 0.133114. Different adaptive clocks preclude ranking the caps by their first loss time alone. The supplementary observer took 5.69 to 7.70 seconds per endpoint with a process peak of 1,190 MiB. These results apply to early spin-only motion. They cannot certify an interacting crossing at 17 sites.

## Reproduction

From the repository root, check the archived measurements with the last two commands. For a fresh replay use a disposable copy and empty cap caches. The combined cap-8 replay now follows the same clocks through the extended horizon. For separate original and extended caches use `--cache "$original" --extra "$extension"` instead.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
d=transition_tdvp.rank_controlled_siip
cache=$(mktemp -d)
python3 -m "$d.caps" "$cache" 8
python3 -m "$d.caps" "$cache" 16
python3 -m "$d.reference.schmidt" --run
python3 -m "$d.reference.sharper" --cache "$cache"
python3 -m "$d.reference.verify" --run
python3 -m "$d.reference.verify"
python3 -m pytest -q transition_tdvp/rank_controlled_siip/reference
```
