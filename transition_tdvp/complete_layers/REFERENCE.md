# Independent physical observer

The [observer](ref.py) constructs the spin density and the principal root without evolving either numerical method. The paired physical and reference bits use spin 0 as the most significant bit. `ref.target(case,m)` returns the full signed comparison target in that order, with no permutation, gauge alignment or normalization during scoring. Initial input conversion belongs to the separate [preparation step](prep.py). The observer's decomposition into symmetry sectors never enters a solver.

## Preparation and physical maps

Construct $K$ in the computational basis on the ring, summing $N$ terms at distance one and $N$ at distance two. The diagonal is $-0.35\sum Z_j$. The other terms flip two spins, so they preserve parity. We check both Hermiticity and the off-block norm of $[K,P]$. In each sector $s=\pm1$ form $\sqrt{1+s\eta}\exp(-K_s/2)$ by real symmetric diagonalization. The Frobenius norm of the assembled operator supplies the square root of the partition function. Both circuits use this same $Y_0$. Independent full-space exponentiation and diagonalization at eight spins cross-check the preparation.

Each update acts on the density by the direct Kraus sum $(1-p)\rho+pF_j\rho F_j^T$. Model A uses the bit flip. In B, a sparse matrix contains both signed amplitudes of the coherent jump. Both terms are present before either side of the matrix multiplication. Each matching uses increasing anchors, alternating even and odd. The last odd anchor maps the last site and site 0 in that order. There are no merged or subdivided channels. Every reference output includes a physical map index $m$ and layer number starting at one. Row zero is the input.

The local Choi matrix is the sum of the two outer products of vectorized Kraus operators. The checks also test trace preservation, $F=F^\dagger$, $F^2=I$ and anticommutation with parity. Acting on $Z_0$ on three sites, the coefficient of $X_0Z_1X_2$ in $(\mathcal F_0\mathcal F_1-\mathcal F_1\mathcal F_0)(Z_0)$ is $-1/64$. For A it is zero. Reversing the order of the first two **layers** gives these Frobenius distances between densities, without reversing the order inside a layer.

| $J$ | $\eta$ | A, 8–12 | B, 8 | B, 10 | B, 12 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.001254783 | 0.000723950 | 0.000409246 |
| 0 | 0.9 | 0 | 0.001265861 | 0.000724996 | 0.000409344 |
| 0.5 | 0 | 0 | 0.006694551 | 0.004837497 | 0.003424424 |
| 0.5 | 0.9 | 0 | 0.006699420 | 0.004837884 | 0.003424455 |

The omitted-bath control is stationary. Its distance at map $m$ is $\|Y_m^{\rm ref}-Y_0\|_F$. Each reference stores every $\langle Z_j\rangle$ and the parity expectation as independently measured diagonal sums. Compare parity to $2^{-m}\langle P\rangle_0$, including any nonzero initial parity when $\eta=0$. For A, the effective single-site probability $(1-2^{-D})/2$ for $D=1,6,10,20$ supplies an additional check at complete layer boundaries only.

## Entropy and support

The two-bit or one-bit channel support is the subsystem $A$. Let $W$ denote a cyclic contiguous window around it, $B=W\setminus A$ and $C=W^c$. The physical operation preserves the reductions on $B$ and $BC$. With changes defined as post minus pre, the loss is therefore

$$
L_W=I_{\mathrm{pre}}(A:C\mid B)-I_{\mathrm{post}}(A:C\mid B)
   =\Delta S(\rho)-\Delta S(\rho_W).
$$

Entropies use natural logarithms. An independent eight-spin test evaluates all four terms of the conditional mutual information at selected maps, including the closing bond. The largest observed discrepancy was $7.11\times10^{-15}$ nats. The observer also recomputes each reduced output by applying the channel directly on the cyclic marginal. Its conservative numerical allowance for loss is $10^{-9}$ nats. Tiny signed losses are retained. For nested windows $W\subset W^\prime$ we verify $L_W\ge L_{W^\prime}$ within the allowances. The difference equals the decrease of the mutual information between $W$ and the added sites under the physical map.

The label `Lw` gives width $w$. Sites outside the channel support are divided evenly. When one site is left over, put it on the left, at the smaller anchor-relative index. Thus A uses left/right neighbor counts 1/1, 2/1, 2/2 and 3/2 for widths 3 through 6. B uses 1/0, 1/1, 2/1 and 2/2. `L5r` puts the surplus site on the right, with 1/2 for B. The primary comparison uses 2/2. The [reference summaries](data/refstats.csv) report the same thresholds on the two original comparison widths 4 and 6, as well as 3, 5 and 5-right.

The `layers` array of each [reference file](data/refs) records the minimum, maximum and counts of small ($L\le10^{-4}$), intermediate and large ($L\ge0.1$) events on each window. The counts refer to individual maps on moving partitions. They do not define an entropy difference over the entire trajectory. For B at eight spins the width-six maxima are $2.2471\times10^{-7}$, $1.2152\times10^{-5}$, $0.352990$ and $0.374784$ for $(J,\eta)=(0,0),(0.5,0),(0,0.9),(0.5,0.9)$. These agree with the independent exploratory values.

### Dependence on placement

At 8, 10 and 12 spins, both primary windows (A with width 5, B with width 6) classify all unbiased outputs as small. Every parity-biased path has a single large loss at the first map and six intermediate losses at maps 2–7. All subsequent primary losses are small. In B that sequence crosses at least one layer boundary.

For interacting B, left and right placement of the extra site in a five-site window give different classifications. Here are the observed ranges for the unbiased ten-spin input after the first seven maps, in nats.

| Window | Neighbors left/right of the bond | Minimum | Maximum | Small events, maps 8–100 |
|---|---|---:|---:|---:|
| 4 | 1/1 | 1.704e-4 | 2.763e-4 | 0 |
| 5 | 2/1 | 6.492e-6 | 1.627e-5 | 93 |
| 5-right | 1/2 | 1.660e-4 | 2.667e-4 | 0 |
| 6 | 2/2 | 2.978e-6 | 1.342e-5 | 93 |

The same separation by placement holds from map 8 onward for both biases at 8, 10 and 12 spins with interacting preparation. Using the six-site loss as a predictor for all three narrower lifts would hide it.

## Exact small-size roots, storage and checks

Since $\rho$ starts block diagonal in parity and each jump exchanges the sectors, the physical state stays block diagonal. After each channel we diagonalize both blocks with double precision and take the nonnegative spectral root. The uncertainty checks include the minimum density eigenvalue, trace, Hermiticity, off-block leakage and $\|Y^2-\rho\|_F$. No reference root is used to take later physical steps. The direct density is kept in double precision throughout.

The table also reports the largest sensitivity estimate $\|Y^2-\rho\|_F/\sqrt{\lambda_{\min}(\rho)}$, including the input. For a positive semidefinite $Y$, the identity $Y(Y-\sqrt\rho)+(Y-\sqrt\rho)\sqrt\rho=Y^2-\rho$ gives this bound on $\|Y-\sqrt\rho\|_F$ at fixed $\rho$. Both the residual and the minimum eigenvalue are measured numerically. This diagnostic excludes error in forming and updating $\rho$ itself.

At 12 spins, a diagonal A input can remain in a diagonal vector under bit flips. For the interacting paths both parity blocks are stored explicitly during the reference calculation. After applying A through anchor $j$, reflection $i\mapsto j-i\bmod N$ preserves the prefix of sites acted on in the current layer. The observer splits each parity block once more by this reflection, checks the off-block residual and squares the reassembled root against the full incoming density after the map. Separate 8-spin tests compare the two parity blocks against full Kraus evolution for A and B, and compare the reflection decomposition against unsplit parity roots for A. This additional symmetry is used only for A. For B at $J=0$ the 12-spin observer uses the same dense representation as at smaller sizes.

Temporary snapshots preserve the input root at double precision. Later target roots are stored in single precision, using only the upper triangles of the parity blocks where appropriate at 12 spins. The measured cast displacement, plus a symmetry allowance for triangular storage, enters every row's scoring radius in addition to $2\times10^{-7}$ for the computed root. The omitted-bath radius is $4\times10^{-7}$ because both endpoints are computed before storage conversion. These base allowances are empirical. The separate solver guard applies on top. Direct full-space exponentiation and eigendecomposition for all eight-spin inputs and selected outputs gave maximum root discrepancies of $1.78\times10^{-14}$ and $3.31\times10^{-8}$ respectively, including the storage cast.

Across 24 paths and 3,600 physical outputs the maximum root radius was $2.376\times 10^{-7}$. The largest residual sensitivity estimate including the inputs was $2.25\times 10^{-11}$. The maximum parity discrepancy was $6.39\times 10^{-16}$ and the largest marginal discrepancy was $3.57\times 10^{-15}$. The nearest measured loss to either classification threshold was $8.25\times10^{-7}$ nats away, well beyond the $10^{-9}$ loss allowance.

## Reproduction

Set `LAYERS_WORK` to scratch storage and `LAYERS_OUT` to a fresh output directory, with one BLAS thread and the same settings as in [the reproduction guide](REPRODUCE.md). The first command creates just the common inputs. Full regeneration can run in separate processes on disjoint case lists.

```sh
mod=transition_tdvp.complete_layers
python3 -Bm "$mod.ref" inputs 8 10 12
for n in 8 10 12; do
    for suffix in 00 01 10 11; do
        python3 -Bm "$mod.ref" run "A$n-$suffix" "B$n-$suffix"
    done
done
python3 -Bm "$mod.ref_check" fresh
```

The `fresh` mode needs completed trajectories and their temporary target files and writes `refstats.csv`. With the saved data, use `python3 -Bm transition_tdvp.complete_layers.ref_check check`. Mode `core` checks only sizes 8 and 10. The latter two commands need no saved target matrices.
