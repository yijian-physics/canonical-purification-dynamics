# Driven spin reference

The driven protocol keeps the original preparation label and fixes its map probability. Between completed layers it applies one product rotation on the even zero-based sites, endpoints included. The density changes reported on both rotation and bath rows are Frobenius norms of consecutive physical density differences. Only the bath rows increment the map count. A product rotation can have nonzero state change while leaving every CMI invariant.

## Physical observer

For the initial density, `driven.py` uses the archived nine-site physical observer, the decoupled preparation when $V=0$, and the independent Chebyshev propagation for the eleven-site interacting case. It transforms the latter back to physical spin coordinates before the first bath map. All later operations use the entire even spin sector. No local pair-exchange symmetry or composition of bath probabilities is assumed.

Starting from the vacuum, each XX term flips two bits, and each field or interaction term is diagonal in the computational basis. Every Hamiltonian, jump, bath flip and rotation therefore preserves $P=\prod_i Z_i$. In particular a rotation multiplies an even-sector row $x$ by
$$
 u(x)=\exp\left[-\frac{i\pi}{8}\sum_{j\text{ even}}(1-2x_j)\right]
$$
and multiplies a column $y$ by $\overline{u(y)}$. A bath map is a mixture of the density and the density with both flipped sites permuted on both indices. The observer diagonalizes a $256\times256$ or $1024\times1024$ density at every event. It embeds the positive square root in the full spin basis for scoring, counting the entire MPO component outside the sector in the signed distance.

For each width 3 through 6, the observer takes the after-minus-before entropy change of the whole spin state minus that of the boundary-clamped window. The two other CMI terms cancel because a trace-preserving bath acts only on $S$. For a rotation all four entropies are invariant. The reported rotation residual at each width is the signed gain difference of largest magnitude over every map position. The code keeps the small signed residuals.

## Independent checks

Run from the repository root with a single BLAS thread. Set `STUDY_OUT` to direct the JSON file to a separate directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.multilayer_scaling.driven_test
```

The check repeats two layers with one intervening rotation for both sizes and all four baseline preparations. It evolves the vacuum by the full physical spin generator with the Taylor implementation in `interacting_scaling/physical/direct.py`. It applies the bath with spin-axis reversals and independently constructs the rotation with a Kronecker product of on-site factors. It retains the full density throughout and removes exactly zero rows and columns only for diagonalization, detected from entries. A separate eigenvalue driver constructs the reference root. The script checks the density, parity leakage, state changes, the root and its rotation covariance, signed scores including an odd-sector probe, and the full four-entropy CMI expression on every bath map and every rotation window.

The empirical allowances are $2\times10^{-7}$ in root distance and $10^{-10}$ nats per loss. The common grading guard adds another $2\times10^{-6}$ to the root allowance. These choices cover finite-precision discrepancies in the two-layer checks. Later layers rely on the parity argument and repeated eigensolves. The allowances are empirical throughout, without a rigorous floating-point certificate.

Across the [eight checks](driven_checks.json) there were 72 bath maps and eight intervening rotations. The full-spin densities had exactly zero support outside the retained sector. The maximum density discrepancy was below $9.0\times10^{-16}$ in Frobenius norm. The principal roots differed by at most $5.25\times10^{-8}$. Direct CMI losses and gain differences agreed to within $3.07\times10^{-14}$ nats, and the largest absolute change in directly computed CMI across a rotation was below $6.22\times10^{-15}$ nats.

To interpret the scale of the empirical root allowance, let $d=2^{N-1}$ be the sector dimension. The random-unitary channels are Frobenius contractions, and the rotations are isometries. For two positive sector densities, the Powers–Størmer inequality gives

$$
\|\sqrt{\rho}-\sqrt{\sigma}\|_F
\le \sqrt{\|\rho-\sigma\|_1}
\le d^{1/4}\sqrt{\|\rho-\sigma\|_F}.
$$

At the observed density discrepancy and largest $d$, the right-hand side is about $1.70\times10^{-7}$. The measured discrepancy compares two numerical calculations and does not bound either calculation's error against the continuum solution.
