# A root-only global error certificate

The inputs are the actual stored Hermitian roots, their times, an initial density-error upper bound and the known generator. An interval observer returns a density-error increment in full trace norm. An immutable accumulator adds accepted increments and a separate endpoint sign estimate converts the result into a **signed** Hilbert–Schmidt root-error bound. The algorithm uses numerical endpoint derivatives from the physical generator only. [Implementation](certificate.py) · [Polynomial coefficients](defect_reconstruction.py) · [Native trace bounds](trace_bounds.py)

## Stability theorem

Let $\Phi(t,s)$ be the CPTP propagator on a finite chain with generator $\mathcal L_t$. Its true initial condition is $\rho(0)$. Take Hermitian stored roots $X_j$, normalized in Frobenius norm when the normalization cap is used. Join their squares by a piecewise differentiable Hermitian reconstruction $\sigma$. Permit finitely many jumps, including any difference between an initial reconstruction and the supplied initial root. Suppose $C_0\geq\|X_0^2-\rho(0)\|_1$. Define

$$
C_\rho(T)=C_0+\sum_j\int_{t_j}^{t_{j+1}}\|\dot\sigma-\mathcal L_t\sigma\|_1\,dt+
\sum_k\|\sigma(t_k^+)-\sigma(t_k^-)\|_1 .
$$

Then $\|X(T)^2-\rho(T)\|_1\leq C_\rho(T)$. If $s(T)$ bounds the negative-part Frobenius norm of the **stored** $X(T)$, the signed root error satisfies

$$
\|X(T)-\sqrt{\rho(T)}\|_F\leq 2s(T)+\sqrt{C_\rho(T)} .
$$

**Proof.** On each continuity interval, differentiate $\Phi(T,t)\sigma(t)$. Integration gives $\Phi(T,t_{j+1})\sigma(t_{j+1})-\Phi(T,t_j)\sigma(t_j)$ as the propagated defect integral. Sum the intervals, add the propagated jumps and initial error. For Hermitian $Y=Y_+-Y_-$, positivity and trace preservation give $\|\Phi(Y)\|_1\leq\operatorname{Tr}\Phi(Y_+)+\operatorname{Tr}\Phi(Y_-)=\|Y\|_1$. The triangle inequality proves the first assertion. Positivity between stored times is unnecessary for this step. Since $\sqrt{X^2}=|X|$, the Powers–Størmer inequality gives $\||X|-\sqrt{\rho}\|_F^2\leq\|X^2-\rho\|_1$. Also $\|X-|X|\|_F=2\|X_-\|_F$. These facts prove the second assertion. [Powers and Størmer, Lemma 4.1](https://doi.org/10.1007/BF01645492)

**Obtaining the sign bound.** The Frobenius projection of Hermitian $X$ on the positive cone is $X_+$. Indeed for any $Y\geq0$, expanding the square gives $\|X-Y\|_F^2=\|X_-\|_F^2+\|X_+-Y\|_F^2+2\operatorname{Tr}(X_-Y)$. Thus an arbitrary factor $H$ gives $s=\|X-HH^\dagger\|_F$. If $X\geq-\eta I$ on its entire verified support of dimension $r$, take $s=\sqrt r\max(0,\eta)$. A PSD certificate gives $s=0$. A poor witness can be bypassed when another sign bound is tighter. Without a sign estimate the implementation reports an unresolved signed certificate. For a certified stored-root norm upper bound $n$, the triangle inequality gives $1+n$. When $X$ is PSD, $\operatorname{Tr}(X\sqrt\rho)\ge0$ improves this to $\sqrt{1+n^2}$. Exact normalization gives 2 and $\sqrt2$, respectively. Passing the interval result as a dictionary uses its directly contracted endpoint norm, which accounts for normalization drift. Scalar increments may supply the same value as `root_norm_upper`, or disable the normalization assumption with `normalized=False`. A factor can fit an entirely wrong sector, so the density ledger remains necessary.

**Using an occupied gap.** If $X\geq\ell I$ and $\sqrt{\rho}\geq m I$ on their common support, with $\ell,m\geq0$ and $\ell+m>0$, put $E=X-\sqrt\rho$. The identity $XE+E\sqrt\rho=X^2-\rho$ in mixed eigenbases implies $\|E\|_F\leq\|X^2-\rho\|_F/(\ell+m)\leq C_\rho/(\ell+m)$. Weyl's inequality also gives $m\geq\sqrt{\max(0,\ell^2-C_\rho)}$. For the uniform odd SWSSB state, the probability of no Poisson events gives $\sqrt{p_s(t)}\geq 2^{-(N-1)/2}e^{-Nt/2}$ on every odd configuration. The code uses the largest justified true-root lower bound, and the minimum of the available signed error bounds. The gap benefit can decay exponentially with system size or time. A bound on a restricted positive block requires the numerical and true states to be supported there. Dark occupation monitoring alone leaves the full support dimension in force.

## Integrating the physical defect without quadrature

Use $u=(t-t_j)/h$, $q_i=X_i^2$, $d=q_1-q_0$ and $f_i=\mathcal L q_i$. The integrand with respect to $u$ is $\|d\sigma/du-h\mathcal L\sigma\|_1$. If its operator-valued argument has Bernstein coefficients $b_0,\ldots,b_p$, positivity of the scalar basis and $\int_0^1 B_k^p(u)du=1/(p+1)$ give the certified interval increment

$$
I=\frac1{p+1}\sum_{k=0}^p U(b_k),\qquad U(b_k)\geq\|b_k\|_1 .
$$

Each interval and coefficient may choose its tightest valid alternative. Linear combinations, products, and generator applications use the **actual** endpoint data.

| Reconstruction | Coefficients of the scaled defect in increasing Bernstein order |
|---|---|
| Linear in density, $q_0+ud$ | $d-hf_0$, $d-hf_1$ |
| Linear in root, $(X_0+u(X_1-X_0))^2$, with $C=(X_1-X_0)^2$ | $d-C-h f_0$, $d-h(f_0+f_1)/2+h\mathcal L C/2$, $d+C-h f_1$ |
| Cubic Hermite density | $0$, $2d-4hf_0/3-2hf_1/3-h^2\mathcal L f_0/3$, $2d-2hf_0/3-4hf_1/3+h^2\mathcal L f_1/3$, $0$ |

For the linear-root formula, $X_0\Delta+\Delta X_0=d-C$ also holds for noncommuting Hermitian roots. To derive the Hermite row, use cubic control points $q_0$, $q_0+hf_0/3$, $q_1-hf_1/3$, $q_1$. Write quadratic derivative coefficients $3(P_{i+1}-P_i)$, elevate to degree three and subtract $h\mathcal L P_i$. The two endpoint zeros are *symbolic identities for the exact reconstruction*. The evaluated middle coefficients propagate every source and endpoint approximation. Computing zeros by subtracting separately truncated terms would create additional roundoff or truncation. Midpoint de Casteljau subdivision yields two separately bounded subintervals, each weighted by one half. Repeated subdivisions need no sampled quadrature; any introduced TT compression is charged. Gauss–Legendre integrals in the calibration files are independent numerical diagnostics.

On a smooth exact path with bounded derivatives and fixed generator, a linear density reconstruction has scaled defect $O(h^2)$ per interval and an accumulated bound $O(h)$ at fixed horizon. The same order generally holds for linear interpolation of a smooth root. A cubic Hermite reconstruction of a smooth exact density has scaled defect $O(h^4)$ and accumulated bound $O(h^3)$. Endpoint one-step defects $O(h^3)$ from a second-order numerical scheme can instead dominate and yield accumulated $O(h^2)$. The gap-free CP conversion halves these orders; a uniform positive common gap can retain the density order. A fixed-bond projected evolution may have a persistent physical defect as $h\to0$. No smooth-root order assumption is needed for a finite rank-opening interval. Use the density Hermite or linear formula directly at its stored endpoints.

**Path conventions.** Accepted half-step checkpoints may be used as additional knots. A single polynomial between accepted endpoints is also a legitimate density reconstruction, even for endpoints affected by a repair, bridge, normalization or truncation. Its defect already reflects those endpoints. If pre-/post-states are separate knots at the same time, add exactly one physical-density jump and re-evaluate the sign. A sign flip preserving the square has zero density jump. At a generator switch split the interval and pass the correct one-sided generator to each piece. The API accepts a single time-independent generator per interval. An unrepresented initial compression needs a proved initial density bound. For Hermitian $X,Y$, $\|X^2-Y^2\|_1\leq(\|X\|_F+\|Y\|_F)\|X-Y\|_F$. More generally the same inequality holds for $XX^\dagger-YY^\dagger$ by factoring the difference and applying Schatten Hölder twice.

## Trace norms and audited tensor arithmetic

**Rank times Frobenius.** Cauchy–Schwarz on singular values gives $\|D\|_1\leq\sqrt{r}\|D\|_F$. The default $r=2^N$ is the physical dimension. Both endpoints and the generator of a structurally occupied odd-diagonal trajectory preserve an exactly $2^{N-1}$-dimensional sector. The tensor virtual bond dimension supplies no operator-rank bound. Declaring a smaller dimension requires independent justification for every exact defect coefficient.

**Weighted Hilbert–Schmidt.** For a normalized full-rank auxiliary $\tau$, factor $D=(D\tau^{-1/2})\tau^{1/2}$. Schatten Hölder gives $\|D\|_1\leq\|D\tau^{-1/2}\|_F$, since $\|\tau^{1/2}\|_F=1$. The quantum implementation multiplies on the right physical matrix index. It builds one-site marginals of the incoming numerical root's square, normalizes and mixes each with $0.12\, I/2$. The uniform choice reproduces the dimension bound. For a verified diagonal odd sector we may instead condition any positive mass function $q(s)$ on that sector: if $Z_o$ is its odd mass, $\sum_{o}|d_s|\leq\sqrt{Z_o\sum_o |d_s|^2/q(s)}$. We bound the square sum by the one over all configurations of the approximate coefficient. A normalized nearest-neighbor Markov auxiliary uses regularized one- and two-site marginals of the incoming numerical $X^2$. Inverse square-root transition factors and $Z_o$ contract with virtual dimension two. This correlated auxiliary can beat the product bound. Correlation patterns or extremely small auxiliary probabilities can also make it worse; the reported minimum always includes the uniform bound. For an unverified support, use a full-rank weight on the whole Hilbert space. An inverse set to zero on an unverified sector can miss the entire trace norm.

**Row blocks.** Split up to two leading physical-row sites into orthogonal projectors $P_i$. Then $\|D\|_1\leq\sum_i\|P_iD\|_1\leq\sum_i\sqrt{r_i}\|P_iD\|_F$ with $r_i$ the number of rows in the block. For diagonal odd storage, each of the $2^k$ prefixes has $2^{N-k-1}$ allowed configurations whenever $k<N$. The cheap contraction uses one right-orthogonalization and a few fixed-prefix matrices, and retains cancellation in each physical coefficient. This is a structured operator decomposition bound.

**Forming each coefficient.** Every represented TT quantity is a pair $(\hat v,e)$ with $\|v-\hat v\|_F\leq e$ in exact arithmetic. At a TT-SVD, sweep against orthonormal right environments; add the sum of discarded singular norms, a telescoping bound on the cut errors. Addition propagates $\sum |w_i|e_i$. Squaring a Hermitian or approximate matrix propagates $e(2\|\hat v\|_F+e)$. If $\|\mathcal L\|_{2\to2}\leq L$ and $\|\mathcal L-\widetilde{\mathcal L}\|_{2\to2}\leq\delta$, then the new error before rounding is at most $Le+\delta\|\hat v\|_F$. The source uses the exact coherent local superoperator. The induced norm is bounded by $\sum_j 2\|J_j\|_\infty^2$, namely $4(N-1)$ for the pump or $8(N-1)+4$ for S120 including endpoints. For SWSSB the observer compiles the known two-/three-site event tables into the population generator directly with a charged operator-Frobenius TT-SVD remainder. Writing $\mathcal L=N(C-I)$, the event-average stochastic $C$ has $\|C\|_1=1$ and $\|C\|_\infty\leq2-\alpha$, so $L=N(1+\sqrt{2-\alpha})$ is valid. This construction uses the numerical roots and *generator*, without evaluating any independent physical trajectory.

For the true coefficient $D$ supported in an $r$-dimensional sector $P$, $\|D\|_1\leq\|P\hat DP\|_1+\sqrt r\,e$. In a generic rank-only bound one can similarly use the true left and right singular supports for this proof, without constructing them. The full weighted or row-block estimates bound the compressed first term by compression contractivity; odd-specific weights and row counts require the explicitly verified odd sector. For the Frobenius bound, $\|D\|_F\leq\|\hat D\|_F+e$. Thus every chosen coefficient bound includes its own propagated remainder. The optional odd-diagonal view of a general MPO first projects exactly in tensor algebra and provides a bound for the physical-density jump to that view using the common-factor inequality. Our six-site validation charges this at both ends of each such interval.

**Physical information boundaries and cost.** Dense calibration uses true trace norms of numerical defect coefficients, never true trajectory values in the certificate. Native functions use local cores, matrix products, QR/SVD of bond-size matrices and regularized local marginals. Their memory and time are polynomial in length, input and working bonds at fixed local dimension. Exact products before TT-SVD can temporarily square a root bond, and generator application multiplies it by its automaton rank. Tight trace bounds or low truncation error can demand large work bonds in practice. The cost of extracting an independent physical reference is separate. Reported values cover analytic and truncation errors in **exact arithmetic**. LAPACK decompositions and contractions use ordinary float64/complex128; the tabulated inequalities have no directed-rounding or interval-arithmetic enclosure. We independently compare every calibration checkpoint and validate with explicit tolerances. Extremely small bounds, especially near algebraic cancellation, remain subject to floating-point resolution. [Calibration data](results/certificate_calibration/summary.json) · [Synthetic refinement](results/certificate_calibration/refinement.json)


## Initial-state arithmetic

The binary64 uniform-ring initializer performs charge-block TT rounding and normalization. Even when its analytic formula is known, assigning zero initialization error to the resulting cores would lose an error term. Let $r=2^{N-1}$ and $x_s$ be the **actual** root amplitude. The initializer observer verifies the local even-sector zeros and contracts exact dyadic transfer matrices for $M_j=\sum_s x_s^j$, $j=1,2,4$. Nonzero entries in an input core share a power-of-two denominator. Integer Kronecker transfers followed by exact division yield each moment without constructing a population array. The initial density allowance is $\sqrt{r(M_4-2M_2/r+1/r)}$. The signed root distance is $\sqrt{1+M_2-2M_1/\sqrt r}$. Rational lower/upper square roots and conversion to binary64 round outwards. At $N=6$ the two allowances are $1.733\times10^{-15}$ and $8.661\times10^{-16}$ rounded up for display. At $N=32$ they are $1.142\times10^{-14}$ and $5.706\times10^{-15}$. This inexpensive initial calculation does not enclose the subsequent floating-point TT arithmetic. The coherent vacuum starts from exact binary local cores $[1,0,0,0]$. [Initial-state evaluator](initial_bounds.py) · [Exact small-ring replay](rational_ring.py)

## Measured tightness on three physical trajectories

The calibration runs the inherited finite-size **numerical** root evolution on a common fixed-width mesh for each pair of arms. It then evaluates all three polynomial defects on every accepted pair of stored endpoints as native TT contractions and as explicit dense audits. The independent scorer starts after numerical integration. The coarse time steps and restricted caps deliberately include trajectories with substantial physical errors. Independent small-system scores use binary64 and the analytic mode solution for the pump. The ring uses the model's physical population solution, and S120 uses its physical density reference and PSD square root. [Reproduction script](certificate_calibration.py) · [Per-run results](results/certificate_calibration/summary.json)

| S-II-P case | Exact-reference signed error | Native root-only CP upper bound | Full density error | Native density upper bound |
|---|---:|---:|---:|---:|
| Four-site pump, $\chi=2$, $T=0.25$ | 0.44487 | 1.18045 | 0.62522 | 1.39347 |
| Four-site pump, $\chi=16$, $T=0.25$ | 0.004908 | 0.22209 | 0.00817 | 0.04932 |
| Four-site S120, $\chi=2$, $T=0.25$ | 0.09527 | 0.76667 | 0.13787 | 0.58778 |
| Four-site S120, $\chi=16$, $T=0.25$ | 0.005133 | 0.28286 | 0.00862 | 0.08001 |
| Six-site SWSSB, $\alpha=0.15$, $\chi=4$, $T=2$ | 0.01611 | 0.33649 | 0.01453 | 0.11322 |
| Six-site SWSSB, $\alpha=0.44$, $\chi=4$, $T=2$ | 0.03179 | 0.48200 | 0.03867 | 0.23233 |
| Six-site SWSSB, $\alpha=0.80$, $\chi=4$, $T=2$ | 0.01870 | 0.42976 | 0.02793 | 0.18469 |

All 14 runs reached their requested horizon. Across 238 accepted checkpoints the greatest signed excess $e_{\rm CP}-B_{\rm CP}$ was $-6.7450\times10^{-6}$, and the greatest density excess was $-4.5495\times10^{-11}$. The largest observed negative-part norm was $1.27\times10^{-15}$ rounded up. The witness overestimated it at every checkpoint, including on trajectories with large positive-root error. For these small audits, dense eigenvalues supply the endpoint sign certificate; the production native runs use the independent sign checks described in their respective reports. The charged ring view of a general MPO incurs up to $3.13\times10^{-15}$ in density-jump allowances per interval. Any gap estimate on this view is transported back to the stored root by its observed Frobenius distance. [Checkpoint trajectories](figures/certificate_trajectories.png)

| CP target | Actual successes at end, out of 14 | Certified successes at end | Actual successes at checkpoints, out of 238 | Certified successes at checkpoints |
|---|---:|---:|---:|---:|
| $10^{-2}$ | 4 | 0 | 98 | 18 |
| $10^{-3}$ | 0 | 0 | 14 | 8 |
| $10^{-4}$ | 0 | 0 | 6 | 4 |

Here “certified” uses the exact-arithmetic bounds evaluated in ordinary floating point. Each certified checkpoint satisfied its independent score. A bound exceeding target leaves the checkpoint unresolved by this certificate. The comparison tracks separately the following ratios at the three representative S-II-P endpoints plotted below.

| Source of slack | Pump $\chi=16$ | S120 $\chi=16$ | SWSSB $\alpha=0.44$ |
|---|---:|---:|---:|
| Accumulated Hermite Bernstein trace sum / direct quadrature | 1.0000 | 1.0000 | 1.0002 |
| Native trace bound / explicit Bernstein trace sum | 1.509 | 1.478 | 1.382 |
| Direct integrated defect / observed endpoint density error | 3.999 | 6.283 | 4.346 |
| $\sqrt{\|\delta\rho\|_1}/\||X|-\sqrt{\rho}\|_F$ | 18.42 | 18.08 | 6.19 |
| Total CP bound / observed signed root error | 45.25 | 55.10 | 15.16 |

Ratios with denominators below $10^{-13}$ are recorded as missing. The last row is not the product of the four diagnostic ratios: the gap-free formula takes a square root of the accumulated defect and may also use a different reconstruction or a gap estimate. Numerical quadrature serves as an independent diagnostic, using positive Gauss–Legendre weights split at the Bernstein subdivision points. The accumulated defect discards both the propagator's contraction beyond nonexpansion and cancellation between errors at different times. On the high-cap coherent examples, these effects and the square-root conversion dominate subdivision slack. [Slack and refinement figure](figures/certificate_tightness.png)

For the $\chi=16$ pump, the accumulated Hermite rank/Frobenius bound is $0.069$ and the product weight reduces it to $0.049$. For the $\chi=2$ pump, rank/Frobenius gives $1.554$, the product weight gives $3.031$, and the row blocks give $1.393$. The regularized Markov auxiliary also loses on all three of the tested six-site ring endpoints. At $\alpha=0.44$ its bound is $0.267$, versus $0.235$ for the uniform odd sector and $0.232$ for the row blocks. It remains a valid available upper bound. The larger native runs have a separate work/accuracy comparison.

On the commuting qubit, the slopes of the integrated density, root and Hermite bounds on the four smallest step widths are respectively 1.000, 1.001 and 3.000 for exact endpoints. For normalized explicit midpoint root evolution they are 1.000, 1.005 and 2.014. At 160 midpoint steps the signed endpoint error is $5.80\times10^{-7}$ and the integrated Hermite bound is $1.55\times10^{-6}$ in density trace norm, before any sign/gap conversion. This test uses direct root derivatives and does not advance a separate density. [Refinement values](results/certificate_calibration/refinement.json)

The native observer used working cap 32 and reached intermediate bond 112–256 in this calibration. Each per-run summary includes numerical evolution wall time and separate native certificate wall time. In this run the respective ranges were 1.26–7.67 s and 1.11–3.23 s. The largest floating excess of the independent quadrature over its explicit Bernstein upper bound, across all three reconstructions, was $4.34\times10^{-19}$. Peak resident memory was 47.2–49.3 MiB as a worker-process high-water mark, including dense calibration/scoring and any earlier case in that worker. It does not isolate native contraction memory. From the repository root, run the following commands to repeat the tests, the calibration and both figures.

~~~sh
python3 -m pytest -q transition_tdvp/root_only_certified/tests/test_certificate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -m transition_tdvp.root_only_certified.certificate_calibration --workers 2
python3 -m transition_tdvp.root_only_certified.certificate_figures
~~~


The separate native ring observer also checked 1,997 positive-time checkpoints with explicit-population scores available in the deposited sweep. The largest signed and density excesses there were respectively $-3.6561\times10^{-5}$ and $-3.5865\times10^{-6}$. Every archived uniform-ring ledger includes the dyadic initial term. The replay command verifies that the local defect cache belongs to the numerical tensor archive before reusing it.
