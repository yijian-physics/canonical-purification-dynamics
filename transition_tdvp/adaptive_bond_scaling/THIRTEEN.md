# Interacting reference at 13 spins

The [strong](data/refs/13dhalf.json.gz) and [weak](data/refs/13dweak.json.gz) paths evolve the full physical density in an equivalent basis. The observer uses special structure. The candidate algorithms receive only the shared physical input and the prescribed events. A reference requires exponential storage and its construction is excluded from the timing comparison.

Both paths cover 30 baths and four kicks. Every weak bath passes with width three even at $0.01/30$. The worst three-site minimum is 0.02981%. Omitting all baths gives only 0.0480% final error. This path alone cannot show that resolving the bath is necessary. At half mixing, 16 maps pass with width three and 14 require more. The maximum three-site floor reaches 48.75%.

| Layer | Weak peak $L_4$ | Weak peak $L_6$ | Strong $L_4$ count | Strong $L_6$ count |
|---:|---:|---:|---:|---:|
|1|3.854e−6|1.527e−6|4|3|
|2|7.829e−6|3.211e−6|1|1|
|3|1.088e−5|9.012e−6|1|0|
|4|1.370e−5|9.512e−6|1|1|
|5|1.620e−5|1.406e−5|1|1|

Counts use a lower bound of at least 0.1 nats among six baths per layer. All weak losses have upper bounds below $10^{-4}$ nats. Kicks are excluded.

## Sector construction

At $t=\ln 2$ the [coupled Chebyshev propagator](../rank_controlled_siip/reference/basis.py) prepares the density in coordinates of six bond-spin pairs. A 12-bit bond word $x$ embeds as $x\mathbin{\mathrm{xor}}(x\ll1)$ in the even spin sector. This includes all 4096 accessible spin words. Each coherent generator and each bath flip preserves their parity. The solver grade still includes the norm outside that sector.

The Bell labels within each pair are $0+,1+,0-,1-$. Label 3 is odd under exchange. The initial density splits into blocks labelled by the exchange parity of all six pairs. The largest block has dimension $3^6=729$. An untouched pair retains this symmetry. The observer gives up the symmetry on every pair a kick can affect, including both neighbors. For half mixing, dephasing also removes all matrix elements between opposite flip sectors. The code discards that sector label as soon as a kick can break it. Before each diagonalization it checks that every off-block entry is zero.

Writing $F_i$ for the flip of both bits of pair $i$, the physical generators become

$$
Y_j Z_{j+1} Y_{j+2}=-Z_{R,i-1}F_i Z_{L,i+1},
\qquad Z_j Z_{j+1}=Z_{R,i-1}Z_{R,i},\qquad j=2i.
$$

Missing boundary factors are identity. Each $F_i$ is diagonal in the Bell signs. $Z_L$ exchanges signs and $Z_R$ also multiplies odd pair parity by $-1$. The observer uses these as signed permutations to rotate both sides of the density, rightmost generator first. It conjugates the principal root by the same unitary. A separate principal root receives only the kicks, giving the omitted-bath distance at every event. After each changed bath the principal root is recomputed by Hermitian diagonalization of all blocks. An unchanged half-mixing event reuses the exact prior root.

## Physical CMI and support

For a contiguous width-$w$ window, equality of the exterior physical spin words forces the two bond words to agree outside its $w-1$ internal bonds. The code transforms all compatible matrix elements from Bell signs to computational bits by Walsh transforms. It sums by physical indices to obtain the window density and traces out the pair to obtain the buffer. Bath loss is the global entropy gain minus the window entropy gain. For kicks the partition stays fixed on sites 5 and 7. In addition to the window and buffer terms the complement entropy is recomputed if the kick touches either site. The two complement parities are both retained.

[Width-three diagnostics](data/thirteen_w3.csv) evaluate the unique smallest contiguous support at each bath. The [polar calculation](windows.py) decomposes the matrix by the two parity labels on the window row and column. Its unrestricted optimum is unchanged because singular values concatenate across orthogonal blocks. Both pre- and post-map roots are converted back to double precision and normalized before this calculation. For unchanged maps exact identity is used. If width three misses, we record a lower bound of four and the trivial full-chain upper bound of thirteen. Larger widths on those maps were outside this scan.

## Error checks

The [validation record](data/thirteen_checks.json) compares every event of both nine-spin paths against the physical observer with independently prepared density, direct pulse matrices and full CMI. At 13 spins it compares Chebyshev preparation with a [subdivided Taylor calculation](../study_b_prepared_siip/large/core.py) using the same coupled generator. The density discrepancy plus the Taylor truncation estimate gives a preparation sensitivity scale $\delta$. Random-unitary channels contract the Frobenius norm and cannot lower the minimum eigenvalue. For a minimum observed sector eigenvalue $\lambda$ and a principal-root square residual $\epsilon$, the Sylvester estimate

$$
\frac{\delta+\epsilon}{\sqrt{\lambda-\delta}+\sqrt{\lambda-\epsilon}}
$$

gauges root sensitivity to these two perturbations. This estimate omits subsequent arithmetic roundoff. The reference uses the inherited empirical $2\times10^{-7}$ root allowance and $10^{-10}$ nats for CMI loss. The omitted-bath allowance is twice the root allowance. A single-map support floor also includes $10^{-7}$ for numerical evaluation.

Across both nine-spin paths the largest root discrepancy was $3.21\times10^{-13}$ and the largest CMI change discrepancy was below $5.78\times10^{-15}$ nats. The 13-spin Taylor and Chebyshev densities differed by $5.17\times10^{-16}$. The largest estimated sensitivity was $1.09\times10^{-9}$ and the largest observed cast displacement was $2.98\times10^{-8}$ or less.

All dynamics and omitted-root measurements use complex double precision. Only scratch roots for downstream checks use `complex64`. Every recorded cast error must be below $5\times10^{-8}$ and is included inside the root allowance. The observer gives the grader sorted even-word matrices. The candidate remains unnormalized for the signed physical grade.

## Reproduction

Use the same `DRIVE_WORK` and `SCALE_OUT` for the observer and the offline grader. The scratch directory needs about 8 GiB for these paths. The 13-spin observer is slower than the nine-spin validation.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m transition_tdvp.adaptive_bond_scaling.thirteen 13dhalf 13dweak
python3 -m transition_tdvp.adaptive_bond_scaling.thirteen_checks
python3 -m unittest transition_tdvp.adaptive_bond_scaling.thirteen_test
```
