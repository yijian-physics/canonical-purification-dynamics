# A positive spatial root for S120 from spectral moments

The S120 generator is diagonal as a superoperator in the physical $X$ basis. Write $d=2^N$, $e_i=(s_i-s'_i)/2$, $e_0=e_{N+1}=0$ for two spin strings with symbols $s_i=\pm1$. From the polarized numerical product root, each physical dephasing clock multiplies a matrix element by its Gaussian decay. With the prescribed jumps, including the two crossing-bond endpoints, the finite-channel kernel is

$$
B_{ss'}=q^{\sum_{i=0}^N(e_i+e_{i+1})^2},\qquad q=e^{-2t}.
$$

The physical canonical root is $\sqrt{B/d}$. A step adds the duration to the commuting clocks. This representation assumes the specified product preparation and generator. A root readout at a requested time uses only this clock state. It does not reuse an independent physical trajectory. These model-specific readouts can be compared with the genuine spatial Galerkin continuation. [Model and boundary conditions, Eq. S125](https://arxiv.org/abs/2610.18983) · [Clock and transfer implementation](replica.py)

## Why a few copies suffice at late times

Let $\tau(A)=\operatorname{Tr}(A)/d$ and $E=B-I$. A uniform approximation on an interval containing the most extreme eigenvalue can be much more expensive than the target Hilbert–Schmidt distance warrants. In the latter distance, each squared scalar approximation error is averaged over the physical spectrum. Normalized moments $\tau(B^k)$ determine upper bounds for low-degree root approximants. They cost an exponential in the chosen replica order $k$, independent of the physical chain length. The implementation uses orders at most 12.

In $\operatorname{Tr} B^k$ the trace closes the $k$ spin strings cyclically. A spatial column is a word of $k$ binary spins with difference vector $u$. Its weights against the next column $v$ are $q^{\sum_a(u_a+v_a)^2}/2$, with boundary vectors $q^{\sum_a u_a^2}$. The final endpoint sum has one further factor $1/2$. The $N-1$ bulk transfers can be powered by repeated squaring. Rotation, reflection and simultaneous reversal of replica spins allow exact orbit reduction. The code counts integer multiplicities and evaluates the positive transfer outward on a dyadic grid. The scalar exponential is bracketed by neighboring high-precision decimal values. Signed binomial combinations give intervals for $\tau(E^j)$; these traces are nonnegative because $E$ is entrywise nonnegative with zero diagonal. At fixed replica order, the number of matrix products grows as $\log N$. Integer bit costs also depend on precision and the sizes of the moments.

## Sign, normalization and two upper bounds

Choose distinct positive rational $a_i$ and let $p$ be the polynomial of degree $2k-1$ matching the value and derivative of $\sqrt{x}$ at $x=a_i^2$. For $x>0$, the Hermite interpolation remainder has the sign of the $2k$th derivative, which is negative. Continuity covers zero, so $p(x)\ge\sqrt{x}$ throughout the nonnegative half-line. Interpolating $1/\sqrt{x}$ with the same double nodes instead gives a polynomial below that function, because its even derivative is positive. Multiply by $x$ to obtain a polynomial $L(x)\le\sqrt{x}$. The difference vanishes to second order at every node and has value $p(0)$ at zero. Consequently

$$
0\le p(x)-\sqrt{x}\le p(x)-L(x)
 =p(0)\prod_i(1-x/a_i^2)^2.
$$

With $s=\sqrt{\tau(p(B)^2)}\ge1$, the assigned numerical root is $Y=p(B)/(s\sqrt d)$. Normalization can only reduce this upper bound on its distance to the unit physical root. Squaring the last polynomial and contracting its expectation therefore gives a global signed-root certificate using $4k$ replicas. In a second calculation, any such lower polynomial yields $\tau(p(B)\sqrt B)\ge\tau(p(B)L(B))$, since the commuting multiplier $p(B)$ is positive. This gives the upper bound $\sqrt{2-2\tau(p(B)L(B))/s}$. Numerical Gaussian-quadrature nodes can suggest tight interpolation points; they are rounded to rationals and both inequalities are checked over the full positive half-line. Independent scores are excluded from selection. [Polynomial and certificate](moment_root.py)

For an odd Taylor polynomial of degree $j$ about 1, the same upper/lower argument has all nodes coalesced at 1. Its error bound is

$$
\|Y-\sqrt{\rho}\|_F\le \frac{\binom{2j}{j}}{4^j}\sqrt{\tau(E^{2j+2})}.
$$

Every entry of $E(t)$ decreases or remains constant as physical time increases. Expanding the even trace as a sum of positive products proves the same bound at **all later real times**, using the same Taylor readout evaluated from the then-current clocks. This is a continuous-time statement for the mathematical family of approximants. The archive supplies separate enclosures of the actual binary exports at the indicated times. The identity-root upper bound is $\sqrt{\tau(E^2)}$. For an independent direction of evidence, the cubic Taylor majorant $1+E/2-E^2/8+E^3/16$ bounds $\tau(\sqrt B)$ above, giving a lower bound on distance from the maximally mixed root. A stationary substitution can thus be ruled out quantitatively.

## The actual spatial operator

Each power $B^j$ is a physical-site MPO. Its virtual symbol is the vector of differences between neighboring spins on the open replica strip of width $j$. At most $2^{j+1}-1$ distinct symbols occur. The polynomial is their direct sum with coefficients on the left boundary. Its bond is at most 4, 26 or 120 for degrees 1, 3 or 5. The identity has bond one. All interior cores are equal and can share storage. This is a physical-site operator with a concrete left core, bulk core, right core and repeat count. For example, one can reconstruct it in a caller using the loader and rotate both physical legs by a Hadamard for computational-basis observables. [Physical MPO loader and certified exporter](moment_export.py) · [Stored tensors](results/moment_mpo)

The outward exporter first constructs each unscaled component as an exact rational using a dyadic $q$ within the clock enclosure. It distributes a binary64 approximation to $1/\sqrt2$ across sites, bounds the positive normalization with integer square roots, and compares every distinct stored entry with its rational target. Within a single power, each contraction has constant sign. A relative core perturbation $\eta$ therefore costs at most $(1+\eta)^N-1$ relative to that power. The code bounds this by $N\eta/(1-N\eta)$ when $N\eta<1$. It charges the clock enclosure using the maximal total exponent $j[4(N-1)+2]$. Finally it combines the layer bounds by the triangle inequality, weighting each with $\sqrt{\tau(B^{2j})}$ and its coefficient. This includes rounding of the **stored** X-basis tensors. The guarantee applies to the mathematical contraction of those finite tensors. The ideal polynomial is positive and unit-normalized. The same arithmetic allowance bounds both the Frobenius norm of the negative part after Hermitian symmetrization and the deviation of its Frobenius norm from one. Hermitian symmetrization preserves the signed-distance bound if needed. A subsequent lossy compression or an inaccurate client contraction has its own error. The separate fast floating exporter is useful for cross-checks.

The finite-degree cost grows at earlier times, where the spectral measure is broad. A large upper bound records an unresolved target. The run table retains these cases, and the small-chain data also give the actual signed error. [Sampled grid](results/moment_grid.csv) · [Outward-checked exports](results/moment_paths.csv) · [Continuous late-time bounds](results/late_windows.csv)
