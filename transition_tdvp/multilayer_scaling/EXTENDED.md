# Undriven long-chain observers

[Implementation](extended.py) · [Checks](extended_test.py) · [Measured gaps](extended_checks.json)

These calculations prepare shared physical inputs and grade outputs offline. Neither solver can use the edge variables, block boundaries, probabilities composed across repetitions or error estimates.

## Exact product calculation at V = 0

For an open chain the isometry from edge words $b$ to spin words $b\oplus (b\ll1)$ maps an edge toggle to a nearest-neighbor physical XX flip. The odd spin Z eigenvalue is the product of its two adjacent edge Z eigenvalues. Each field therefore belongs to one pair of edges. With zero ZZ coupling the physical operator on the reachable sector is the isometric image of a product of independent two-edge states. [The dimer generator](../dynamical_markov/reference.py) supplies each $4\times4$ preparation. A bath at $j=2k$ acts within pair $k$ by random joint X conjugation.

We propagate those matrices sequentially. Their principal roots give a bond-four physical MPO under the isometry. The global entropy change is the entropy change of the affected pair. For each width we trace a **physical spin** density MPO and subtract the window entropy change. This calculation never treats an edge pair as the physical CMI region. The same procedure applies to a product of larger blocks below. Signed errors use QR of the physical MPO difference. At $V=0$ the truncation radius is zero. The external root guard of $2\times10^{-6}$ is always added.

## Short-time interacting reference

At $V=0.5$, $t=0.01$ only, partition the $m=(N-1)/2$ pairs into $\lceil m/4\rceil$ balanced contiguous blocks. Propagate each block with all its internal ZZ terms and all original jumps. At each cut replace $VZ_i Z_j$ by $V(Z_i+Z_j-1)$, where the field-site indices $i,j$ border the cut. The omitted Hamiltonian is

$$
H_{\rm cut}=4V P_i P_j,\qquad P_i=(1-Z_i)/2.
$$

This approximation changes the preparation. Its effect on every grade is bounded below. An exact solution of each original bath acts within one block. There is no propagation-time splitting and no new approximation at subsequent bath layers apart from arithmetic and measured tensor truncations.

### Purification distance

Use the same Poisson trajectories of unitary jumps for the true and approximate preparation, at rate $\gamma=0.15$ per edge. At any time $s$ the approximate pure trajectory is a product over blocks. At field site $i$ let $I_i$ indicate at least one jump on either incident edge up to $s$, so $\mathbb E I_i\le2\gamma s$.

For a fixed jump realization compare the approximate vector to the one with the **two Hamiltonian edge toggles at $i$ removed**, keeping their jumps. In the latter evolution the two edge bits are a definite word at every time, since all diagonal interactions preserve that word. The sum of the two deleted toggles acts on it with norm $\sqrt 2$ by orthogonality. Integrating the Schrödinger residual, with identical unitary jumps in both paths, bounds the vector discrepancy by $\sqrt2 s$. Thus the probability of a parity differing from the deterministic jump parity is at most $r=2s^2$.

The approximate trajectory's cut projector $P_iP_j$ has variance bounded by $r^2+r(I_i+I_j)$. Indeed, without either jump the two endpoint probabilities multiply across the cut and each is at most $r$. With jumps at just one endpoint the other still gives an upper bound $r$. With jumps at both endpoints the projector differs from its deterministic binary value with probability at most $2r$. Averaging gives

$$
\mathbb E\,{\rm Var}(P_iP_j)\ \le\ 4s^4+8\gamma s^3.
$$

Choose the phase of each approximate trajectory to subtract the scalar expectation of the omitted Hamiltonian from the residual. Alternate cuts form two groups, each with disjoint pairs of blocks. Within a group, all centered cross terms vanish on the block product. With $c$ cuts the group counts are $c_1=\lfloor c/2\rfloor$ and $c_2=c-c_1$. By the triangle inequality in mean square, integration of the two groups' residual norms bounds the RMS vector distance by

$$
\delta=(\sqrt{c_1}+\sqrt{c_2})\,4|V|\,\frac25 t^{5/2}\sqrt{4t+8\gamma}.
$$

Use the shared stochastic record as a purifying register, appending each bath's binary flag coherently with the same weights on both sides. The resulting purifications are matrices $A,B$ with $\|A-B\|_F\le\delta$ throughout the trajectory. The density trace norm gap is at most $2\delta$, so the reported Frobenius **change** per map has error at most $4q\delta$ from the cuts. For the principal roots,

$$
\|\sqrt{AA^\dagger}-\sqrt{BB^\dagger}\|_F\le\sqrt2\,\delta.
$$

To see this, apply the absolute value to the Hermitian dilation with off-diagonal blocks $A,A^\dagger$, and likewise for $B$. The upper diagonal block becomes the desired principal root. Absolute value contracts Frobenius distances between Hermitian matrices by expanding in the two spectral bases and using $||x|-|y||\le|x-y|$ entry by entry. One can restrict the purifying space to the joint span of the rows of $A,B$.

### A dimension-independent uncertainty for the entropy gain

Consider $\Phi(\rho)=\sum_i p_i U_i\rho U_i^\dagger$ with probabilities $(1-q,q)$ and define $G(A)=S(\Phi(AA^\dagger))-S(AA^\dagger)$ in nats. At a full-rank $\rho=AA^\dagger$, put $\sigma_i=U_i^\dagger\Phi(\rho)U_i$. The derivative in direction $D$ is

$$
dG=2\,{\rm Re}\,{\rm Tr}\ D^\dagger\sum_i p_i (\log\rho-\log\sigma_i) A.
$$

For each nonzero $p_i$, $\sigma_i\ge p_i\rho$. For eigenvalues $x,y$ in the respective spectral bases of $\rho,\sigma_i$, weight each pair by $x|\langle x|y\rangle|^2$. Using $(\log z)^2\le z+z^{-1}-2$ at $z=y/x$ and $\sigma_i^{-1}\le \rho^{-1}/p_i$ gives

$$
\|(\log\rho-\log\sigma_i)A\|_F^2
\le {\rm Tr}\,\sigma_i+{\rm Tr}\,\rho^2\sigma_i^{-1}-2{\rm Tr}\,\rho
\le (p_i^{-1}-1){\rm Tr}\,\rho .
$$

The weighted sum of the two square-root factors is $2\sqrt{q(1-q)}$. Along the straight line between normalized purifications the Frobenius norm is at most one. For singular densities first append the same $\epsilon I$ columns to both purifications and then take $\epsilon\to0$. Integration yields

$$
|G(A)-G(B)|\le4\sqrt{q(1-q)}\,\delta .
$$

Tracing out the exterior amounts to relabeling it as part of the purification for the window. This preserves the vector distance. The bath acts entirely inside that window, so the same inequality controls its entropy gain. Subtracting the two gains gives the **CMI-loss radius** $8\sqrt{q(1-q)}\,\delta$ from the cuts. This retains the dependence on the actual per-map probability even on large chains.

### Numerical terms

Each block uses the [exchange-invariant operator basis](../rank_controlled_siip/reference/basis.py). The generator is a Hamiltonian commutator plus unitary jump differences, hence its semigroup is contractive in Frobenius norm. With $a$ the time times a sum of operator-norm bounds for the generator, the Taylor integral remainder is at most $a^{k+1}/(k+1)!$. We use a tail below $10^{-22}$. For a block of $b$ pairs multiply the Frobenius tail by $2^b$ to bound trace norm, add the mass of clipped negative eigenvalues, and take the square root for the principal-root radius. This uses the positive square-root inequality $\|\sqrt X-\sqrt Y\|_F^2\le\|X-Y\|_1$ for positive matrices. Add the measured Frobenius error from refactoring the block root at a per-cut relative tolerance of $10^{-8}$. For total block errors $\eta_i$, the product error is at most $\exp(\sum_i\eta_i)-1$. Add this to $\sqrt{2}\delta$. The subsequent physical input export at $2\times10^{-5}$ is graded as an actual input discrepancy. It is already included in the raw signed distance.

For window entropies the density factorization uses $10^{-12}$. Include its measured trace-norm bound and the Taylor tail in the [window entropy continuity estimate](../study_b_prepared_siip/large/geometry.py). A factor two on the sum of these tiny per-block bounds covers products. Common numerical allowances include $10^{-9}$ nats on the global gain, an additional $10^{-8}$ for interacting blocks and trace allowances of $2\times10^{-11}$ for dimers or $2\times10^{-10}$ for coupled blocks. These are floating-point guards. No interval arithmetic was used. Structural zeros on a repeated half-mixing projection are exact.

## Validation and limits

Run the following from the repository root with single-thread BLAS.

~~~sh
python3 -m transition_tdvp.multilayer_scaling.extended_test
~~~

The [checks](extended_checks.json) include full spin propagation and explicit four-entropy CMI at $N=9$, with deliberately shortened interacting blocks. At $N=11,13$ the complete coupled Chebyshev reference gives principal-root gaps at most $1.009\times10^{-5}$ after 0, 1, 2 and 5 original weak layers. The smallest corresponding radius exceeds $1.259\times10^{-5}$. At $N=15,17,25,33,65$ we also change the maximum block length from four to three, check consistency of all four window widths, and compare the final roots after the first weak layer. At $N=65$ the measured difference between those two roots is $3.63\times10^{-5}$ or less. The largest four-site loss upper bound in that first layer is $8.70\times10^{-5}$ or less. This validates the grading scale separately from the candidates' performance.

The undriven short-time calculation gives no interacting large-chain reference at $t=\ln2$. It cannot be used for the driven case where rotations can couple different blocks.
