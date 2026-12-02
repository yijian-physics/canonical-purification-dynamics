# A positive spatial root for the commuting S120 spin chain

For the finite open interval with the two crossing-bond endpoint channels and a $Z$-polarized product input, the positive-factor solver reaches 32 sites at $t=1$ and 256 sites at $t=2$ with global signed-root error bounds below $10^{-4}$. At 256 sites a degree-32 trial with factor bond 12 gave $7.99\times10^{-6}$, in 71.1 s with a process high-water mark of 307 MiB on the benchmark host. Increasing to degree 48 and factor bond 16 tightened the same 256-site bound to $7.36\times10^{-8}$. At 4096 sites and $t=8$, a separate outward-rational calculation bounds the error of the stationary identity root by $1.193\times10^{-7}$. The latter calculation uses the exact late-time structure of this particular channel. [Stored factors and trials](results/spin_gram) · [Global output table](results/spin_summary.csv) · [Stationary bounds](results/spin_stationary.csv)

These are single, physical finite-channel evaluations from the prescribed numerical vacuum. A request for multiple times recomputes each checkpoint from the initial root. There is no independent evolving density, future-root lookup, force integration or inferred path accuracy between sampled targets. The method exploits commutation and the product initial state. Its finite-channel evaluation differs from midpoint TDVP evolution from the preceding accepted root. The native TDVP experiments in the main study test that latter setting separately.

## Channel and normalized tensors

In the physical $X$ basis write $d=2^N$, $B=d\Phi_t(X_0^2)$, $\tau(A)=\operatorname{Tr}(A)/d$ and $\|A\|_{2,\tau}=\sqrt{\tau(A^\dagger A)}$. The desired physical MPO is $\sqrt B/\sqrt d$. Spatial cores use the paired local output/input coordinate and represent $A/\sqrt d$. Sitewise multiplication in these coordinates includes a factor of $\sqrt2$. This scales the Hilbert–Schmidt calculation without ever constructing $d$-dimensional objects.

For a word $s$ of bits, list its two endpoint bits and all adjacent bit sums, in the order $(s_1,s_1+s_2,\ldots,s_{N-1}+s_N,s_N)$. Write this list as $f(s)$. Each commuting dephasing jump contributes one factor to

$$
B_{su}=\prod_j \exp[-2t(f_j(s)-f_j(u))^2].
$$

The amplitude of the input product is constant in this basis. The local transfer needs only three states carrying the latest difference $s_j-u_j$. An extra state implements $B-I$ directly, suppressing the all-diagonal path. This avoids cancellation when $t$ is large. At output the local Hadamards rotate the factor into the original physical basis. The implementation checks small systems against the independent dense S125 implementation. [Physical channel cores](spin.py) · [Original finite-chain convention](../coherent.py)

## Spectral enclosure without a global eigensystem

Several independent bounds constrain the same $B$ before approximating its root or quarter-root.

* A set of flipped bits splits into $k$ contiguous nonempty intervals. Every interval incurs at least two endpoint difference costs, giving row weight at most $e^{-4tk}$. There are $\binom{N+1}{2k}$ such sets. For an alternating input word each interval incurs exactly those two costs. The maximal off-diagonal row sum is therefore $r=\sum_{k\ge1}\binom{N+1}{2k}e^{-4tk}$. Gershgorin gives $[1-r,1+r]$, intersected with the positive half-line.
* The feature map $s\mapsto f(s)$ is injective. The kernel is a principal compression of a tensor product of local Gaussian Gram matrices, with two or three distinct single-jump labels. Partitioning the ordered jump list into short blocks keeps the exact set of compatible feature substrings inside each block. Products of the block extremal eigenvalues bound the global spectrum by interlacing. Dynamic programming selects the strongest endpoint of each enclosure across allowed partitions. The largest dense eigensolve has at most $2^{b+1}$ rows at fixed block length $b=6$. Dropping crossing channels in a disjoint physical block partition gives another upper bound, since each omitted unit-diagonal positive Schur multiplier is unital. [Block enclosures](spin_spectrum.py)
* For a nonnegative kernel $K$, its spectral radius obeys $\lambda_{\max}(K)\le\|K^k\|_\infty^{1/k}$. Row sums of $B^k$ are partition sums on a strip of $k+1$ copies. The designated row's bits are held fixed within each block; after summing the internal bits an elementwise maximum at the block boundaries gives an upper envelope for every row. For the lower bound, an isometric coordinate compression satisfies $(V^\dagger A V)^{-1}\preceq V^\dagger A^{-1} V$ by the Schur complement. Apply the same strip calculation to the entrywise absolute values of the inverse local Gramians. A numerically ill-conditioned local inversion is skipped. The benchmark strip has six internal copies and maximization blocks of length six. Its work is polynomial in $N$ at those fixed widths. [Strip certificate](spin_strip.py)

## Factored root and a physical residual

The main solver first proposes $G\simeq B^{1/4}$ with a local-bond MPO. It maps the proposed spectral interval to $[-1,1]$, interpolates the scalar fourth root on Chebyshev nodes and uses **backward Clenshaw recursion** with a TT cut after each operation. An optional narrower interval can improve accuracy in the populated spectrum. Any such choice is restricted to the proposal. Every trial uses the full channel and a proven physical lower bound in the verifier.

The returned dimensionless root is $X=G^\dagger G/\|G^\dagger G\|_{2,\tau}$. The corresponding physical root is $X/\sqrt d$. This is a manifestly positive operator, even if the computed polynomial is poor. The numerical representation contains only the factor and its scalar normalization. If the factor has bond $D$, the expanded physical root has bond at most $D^2$. Each retained binary floating-point factor defines a positive Gram operator exactly as a mathematical object.

For certification, compress the normalized Gram to a verification MPO $z$ with an accumulated TT-SVD bound $\eta$. Set $H=(z+z^\dagger)/2$. The exact Frobenius contraction is stable in right-orthogonal gauge. The terms of $H^2$ are evaluated before summation using the smaller bond of $z$, with every verification cut added to an upper bound $\delta\ge\|H^2-B\|_{2,\tau}$. The physical root has never been compressed by this optional verification. In particular, $\|X-H\|_{2,\tau}\le\eta$ and $\|H_-\|_{2,\tau}\le\eta$ by distance to the positive cone. For a proven $B\succeq l I$,

$$
\|X-\sqrt B\|_{2,\tau}
\le 3\eta+\min\{\sqrt\delta,\,\delta/\sqrt l\}.
$$

The second term follows from either Powers–Størmer and $\|A\|_{1,\tau}\le\|A\|_{2,\tau}$, or the two-sided Sylvester equation for $|H|-\sqrt B$. When $l=0$ use the square-root choice alone. Direct Powers–Størmer on $X$ also gives $\sqrt{\delta+\eta(2+\eta)}$, since normalized Schatten–Hölder bounds the trace error from replacing $X^2$ by $H^2$. Take the smaller of these two legitimate final bounds. Consequently **all** discarded intermediate Clenshaw information may be omitted from the proof of this solver; the physical residual of the resulting stored factor detects its effect. It uses no independent density trajectory. [Gram solver, root export and target selection](spin_gram.py)

A second solver provides a signed, trace-normalized Hermitian MPO directly. It uses a gapped Taylor approximation, a positive Chebyshev series, or a finite Fourier factor of the scalar square root. Each discarded norm is propagated through the Chebyshev recurrence using $\|U_j(Z)\|_{\mathrm{op}}\le j+1$. A verified lower bound on the exact polynomial and its approximation error supply the sign condition, and a second physical square residual can sharpen the result. This solver permits smaller explicit-root bonds. Its branch and intermediate-cut error accounting costs additional accuracy on some restricted-bond trials. An auxiliary factor-fit variant compares its stored positive output to this certified signed MPO. [Signed solver](spin.py) · [Positive comparison control](spin_positive.py)

## Measured accuracy and limits

![Positive spatial-root estimates and outward stationary tails](figures/spin_roots.png)

| Sites | Time | Positive-factor trial | Signed root upper bound | Independent global check |
|---:|---:|---|---:|---|
| 8 | 0.5 | degree 48, factor 16 | $1.21\times10^{-4}$ | $1.41\times10^{-5}$ |
| 16 | 0.5 | degree 48, factor 16 | $1.55\times10^{-2}$ | Upper bound leaves $10^{-3}$ unresolved |
| 16 | 1 | degree 32, factor 12 | $1.83\times10^{-6}$ | Residual certificate |
| 32 | 0.5 | degree 32, factor 12, window 0.6 | 0.424 | Upper bound leaves $10^{-3}$ unresolved |
| 32 | 1 | degree 48, factor 16 | $7.57\times10^{-5}$ | Residual certificate |
| 64 | 1 | degree 48, factor 16 | 0.0849 | Upper bound leaves $10^{-3}$ unresolved |
| 128 | 2 | degree 32, factor 12 | $7.47\times10^{-12}$ | Residual certificate |
| 256 | 2 | degree 32, factor 12 | $7.99\times10^{-6}$ | Residual certificate |
| 256 | 2 | degree 48, factor 16 | $7.36\times10^{-8}$ | Residual certificate |
| 256 | 4 | degree 32, factor 12 | $4.14\times10^{-12}$ | Residual certificate |

The finite-time interval proof and TT truncation accounting apply in exact arithmetic. Spectral eigensolves, interval calculations, QR/SVD and the final residual in the general solver use floating point. The small-chain signed comparisons and their maximum numerical discrepancy are deposited with the tables. Figures near the floating-point floor should be read at their arithmetic resolution. The independent dense scoring never feeds into selection. The table records particular trials, and the complete grid includes coarse, narrow-window, and unresolved choices. [Full case table](results/spin_summary.csv) · [Coverage checks](results/spin_checks.json)

The deposited grid contains 239 signed controls, 68 Clenshaw Gram trials and 52 target-selection trials. The target-selection ladder attained 36 targets and left 16 unresolved. Across 141 independently scored small-chain cases, the largest excess of the measured error above its floating-point bound was $1.45\times10^{-13}$ or less. [Complete counts](results/spin_checks.json)

### Fully outward late-time certificate

At a fixed $N,t$ the bond-one identity root has signed error at most $r/(1+\sqrt{\max(0,1-r)})$ from the row bound. If $r<1$, use the rational upper bound $r/(2-r)$. We upper-bound $e^{-4t}$ by $2^{-\lfloor40t/7\rfloor}$ since $e^{7/10}>2$ by its first four Taylor terms. The radius is computed with integer/rational arithmetic. For large sizes, decreasing ratios of consecutive positive binomial terms give a geometric majorant. Exact rational bounds are converted to binary64 with upward rounding. Identity cores alternate local factors 1 and $1/2$, which store the global $I/\sqrt d$ exactly for even $N$. A rational squared-discrepancy allowance accounts for the remaining $1/\sqrt2$ local factor for odd sizes. Thus this late-time algorithm includes actual stored arithmetic; it makes no contraction or spectral-roundoff assumption. At 4096 sites it gives $1.193\times10^{-7}$ at $t=8$ and $6.844\times10^{-49}$ at $t=32$. At $t=4$ its bound can still be vacuous. These data identify a certified tail of the physical evolution without establishing the accuracy of an interpolating path from $0$ to the tail. [Dyadic identity implementation](spin.py) · [Stored-root large-size controls](results/spin_stationary.csv)

## Reproduction

Run from the repository root with a single BLAS thread per worker. JSON trial records carry parameters, error components, elapsed time and the process high-water memory measurement. Six Clenshaw trials include their physical factor tensors and normalization in a compressed NumPy archive. For a saved Gram factor $g$, its site tensors represent a dimensionless operator $G$ divided by $\sqrt d$. The callable `GramRoot.cores()` incorporates the sitewise $\sqrt2$ multiplication and saved normalization to export $X$.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=transition_tdvp.coherent_long_time
python3 -m "$m.spin_run" --workers 2
python3 -m "$m.spin_target"
python3 -m "$m.spin_gram_run" --workers 2
python3 -m "$m.spin_summary"
python3 -m "$m.spin_figures"
python3 -m pytest -q transition_tdvp/coherent_long_time/test_spin.py
~~~

~~~python
from transition_tdvp.coherent_long_time.spin_gram import choose_gram

root, receipt = choose_gram(32, 1.0, target=1e-4)
print(receipt["status"], receipt["cp_bound"])
physical_mpo = root.cores() if hasattr(root, "cores") else root

from transition_tdvp.coherent_long_time.spin_positive import load_gram
saved = load_gram("transition_tdvp/coherent_long_time/results/spin_gram/N256_t2_k48_D16_V16_w1.npz")
print(saved.audit["cp_bound"], len(saved.factor))
~~~
