# First-sweep support at zero coupling

At 1% the worst minimum width reaches **10** at 19 spins and stays there through 99. At 99 spins, an equal division of 1% among the 980 baths of a depth-20 run instead requires **24** sites on the hardest map in the *first* sweep. This comparison changes the local tolerance only. The reference applies before the first kick.

| Spins | Strong 1% | 0.3% | 0.1% | 1% / M, D=5 | D=10 | D=20 |
|---:|---:|---:|---:|---:|---:|---:|
|9|5|5|5|5|5|5|
|11|7|7|7|7|7|7|
|13|7|7|7|7|7|7|
|15|9|9|9|9|9|9|
|19|10|11|11|11|11|11|
|23|10|13|13|13|13|13|
|31|10|13|15|17|17|17|
|47|10|13|15|20|21|23|
|63|10|13|15|21|22|23|
|99|10|13|15|21|23|24|

Every weak map at $p=2\times 10^{-6}$ requires only the minimum geometric width of three in all six columns. Both end pairs ($j=0,N-3$) also need only three sites at strong mixing. The 11-spin third strong map attains its best six-site error **7.09271%** at start 4. At seven sites, starts 0 and 4 reach the numerical floor.

A bulk example explains the 1% plateau. For $j=8$ at $N=19$ every covering width-nine window has error at least 1.55351%. Starting at $j$ and extending one site further right gives 0.95975%. For these windows, moving the chain boundaries farther away by full dimers leaves both exterior Gram matrices unchanged. Maps closer to the right boundary can reach the edge with a narrower window. The mechanism relies on the undriven product structure.

The clamped four- and six-site losses reach 0.1 nats on 140 and 130 of 160 strong maps, respectively. For each size the corresponding counts are $m-2$ and $m-3$. On the weak paths the maxima are $3.987\times10^{-6}$ and $1.220\times10^{-6}$ nats or less. At 99 spins, omitting the entire weak first sweep costs just $5.1331\times10^{-5}$ in root norm.

## Contraction and checks

The [reference MPO](../dynamical_markov/spatial_reference.py) embeds $m$ independent bond pairs using the XOR isometry. Conjugation by the bath flip affects only the central pair of the physical triple. At $t=\ln 2$, use the principal root of $(1-p')a+p'FaF$ at each odd site, with $a$ the prepared dimer density and $p'$ equal to $p$ on completed pairs and zero elsewhere. Thus only the core at $j+1$ changes. The solver never sees these factors.

For each covering window the two exterior matrices coincide. Their Gram matrix is diagonal because the physical XOR labels and the fixed outer boundary determine the cut labels. A chain boundary contributes the selector for label zero. A cut next to an exterior copy contributes ones. A cut next to an exterior dimer contributes the squared-amplitude marginal at that cut. The Kronecker product gives the 16 column weights.

1. Grow the interior one site at a time, retaining its reduced QR factor on the two open cut labels. Cache the factors by the two displacements from $j+1$.
2. Multiply each column by the square root of its exterior weight and normalize, giving $X,Y$. The nonzero singular values of $Y X^\dagger$ equal those of the full cross matrix because the exterior is common and the QR bases are isometries.
3. With $Y X^\dagger=U S V^\dagger$, evaluate $\|U V^\dagger X-Y\|_F$ directly. Only the at-most-16 dimensional factors enter the polar decomposition. This avoids cancellation at small distances. The maximum discrepancy in the squared nuclear-norm identity across 221,160 windows was $1.59\times10^{-15}$.

Reference uncertainty enters additively by the triangle inequality. The calculation uses a numerical allowance of $10^{-9}$ per exact analytic root plus $10^{-9}$ for the polar residual, and $10^{-9}$ nats for CMI loss. These are empirical floating-point allowances. The one-map optimum gives no construction cost or trajectory guarantee.

For each clamped window the CMI loss is the global entropy gain of the updated dimer minus the entropy gain of the physical window, since tracing out the flipped pair removes the action of the channel. The window density is obtained from density MPO trace transfers. The omitted-bath overlap after $k$ updates equals the single-dimer root overlap to power $k$, evaluated via the squared dimer distance.

[Tests](dimer_test.py) compare all seven-spin windows at both probabilities to sparse physical preparation and dense roots. Widths three and four use the full cross-matrix SVD, larger widths use dense unfolds with QR. The same test checks four-entropy CMI and the omitted root. Other checks compare the archived 11-spin six-site floors, recompute 99-spin bulk examples by full-chain Gram contraction, and verify all window inclusions and thresholds. In the auxiliary Gram check alone the exact eight-dimensional null space of the width-three half-mixed block needs a roundoff cutoff. The production QR code has no rank cutoff.

## Records and regeneration

[Per-map minima](data/dimer.csv) contain six goals per map. `D5`, `D10` and `D20` designate $0.01/M$ with $M=mD$. `w_min` and `w_max` are the smallest widths with a possible and a definite pass under the numerical allowance. They agree in every row. `width` uses the latter. `left` is the point minimizer and `positions` lists all starts indistinguishable within the allowance. `event` starts at one, `j` and `left` at zero. `edge` labels end pairs. `loss4` and `loss6` are signed nats, `omit` and `d` are root distances. [All windows](data/dimer_windows.csv.gz) include the squared-identity residual.

From the repository root, run the following commands. `SCALE_OUT` optionally selects a fresh data directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m transition_tdvp.adaptive_bond_scaling.dimer
python3 -m unittest transition_tdvp.adaptive_bond_scaling.dimer_test
```
