# Projected root dynamics and adaptive integration

For a Hermitian operator $X$ with $\rho=X^2$ and $\mathrm{tr}(X^2)=1$, differentiation gives $\{X,\dot X\}=\mathcal L(X^2)$. For an orthonormal real Frobenius tangent frame $B$, S-II-P solves

$$
K v=b,\qquad K v=B^*\{X,Bv\},\qquad b=B^*\mathcal L(X^2).
$$

Projection precedes inversion. We apply the same [matrix-free MINRES](../general_offcritical/solver.py) in each representation. The [ring](ring.md) uses real amplitudes of physical words and the [spin chain](spin.md) uses a Hermitian operator train in a Pauli basis. These frames contain two-site variations and a radial direction. Remove the latter after solving, then compress the velocity to at most twice the current root cap. An optional [one-site MPO control](pump.md) tests a smaller spatial tangent on the pump. All spatial inputs are physical roots. No calculation here measures, stores or conditions on the global parity of the ring.

## A common integration rule

The [driver](integrate.py) sees addition, scaling, distance, retraction and projected forces. It receives neither the loss nor the exact state. The [extended settings](study.py) used across the models are $10^{-5}$ relative residual tolerance, 48 MINRES iterations, initial storage ceiling 8, maximum 20, and work ceiling twice the current storage ceiling. The small and large loss paths use the same values. The ceiling only affects tensor trains. The spin rounder also drops small singular values with relative budget $1.5\times10^{-4}$. The ring keeps available directions down to its numerical rank cutoff.

For a trial step of length $h$, let $R$ be the root retraction and $F$ the projected velocity in the current chart. Use the two classical RK4 midpoint evaluations to detect curvature before paying for the last stage. For smooth unconstrained dynamics,
$k_3-k_2=(h^2/4)F'(X)^2 F(X)+O(h^3)$.
The distance $D=h\|k_3-k_2\|/6$ is thus a third-order indicator. It samples a particular derivative and does not bound the RK4 error. Compression, rank changes, inaccurate solves, and a poorly conditioned positive branch can affect it.

~~~text
For each requested checkpoint u
    While t < u
        k1 = F(X)                                  # current accepted root
        limit the proposal by 0.24 / norm(k1) and the last suggested step
        divide the remaining interval evenly into steps below that limit
        repeat
            k2 = F(R(X + h k1/2))
            k3 = F(R(X + h k2/2))
            D = h distance(k2,k3)/6
            next = h clip(0.9 (0.003 / max(D,1e-30))^(1/3), 0.2, 2)
            if D <= 0.003 break
            h = next                               # retry using the same k1
        k4 = F(R(X + h k3))
        Y = R(X + h (k1 + 2 k2 + 2 k3 + k4)/6)
        if any of these four retractions moved the normalized trial by
           more than 0.002 and capacity remains
            grow the ceiling by 1.5 up to 20 and retry from X
        else
            accept Y and advance t by h
~~~

The accepted step uses classical fourth-order weights. No fourth-order guarantee is assumed for a truncated or rank-changing trajectory. The cap test is a resource policy. At the maximum cap the algorithm advances and reports the discarded displacement. It never consults a reference. The driver retains endpoints for subsequent independent scoring. A streaming implementation could discard them or write them to disk.

The fixed-grid controls use Ralston RK3 or classical RK4. The first controller uses a fixed ceiling of 8, warm seeds and 64 iterations. The extended policy starts every solve from zero. This removes velocity components inherited from prior inexact solutions in directions on which the anticommutator is almost singular. At $\lambda_i(X)+\lambda_j(X)\approx0$, a sizeable error in the corresponding velocity can have a small residual. Cold restarts and the finite iteration budget regularize such components heuristically. See the [separate switches](results/ablation.csv). Neither choice certifies positivity. Receipts report the relative residual of the projected system before velocity compression, iteration misses, and the maximum stage retraction including rejected attempts. A small projected residual does not control the discarded orthogonal source.

Rank-deficient inputs require a branch choice. The original polarized quench uses the existing [conditional Gram opening](../compact_siip/spin_open.py) at 0.01, with a six-site opening window and positive shift, followed by ordinary storage retraction. The vacuum gain opening uses the leading angle $\Theta=\sqrt{0.001\,G}$, so $C=0.001\,G+O((0.001\,G)^2)$. Both opening errors enter the score. Positive-time continuations instead receive their indicated starting root. An unpopulated sector acquiring population at a later time would need a fresh opening.

## Gaussian contraction of the many-body equation

The [Gaussian adapter](gaussian.py) applies to real number-conserving Gaussian roots with arbitrary linear gain and loss jump Gram matrices $G,R$. We use a symmetric matrix $\Theta=U\,\mathrm{diag}(\theta_i)U^T$. In the instantaneous orbital basis the many-body root has diagonal factors $x_i=(c_i,s_i)$, with $c_i=\cos\theta_i,\ s_i=\sin\theta_i$. The oriented frame is $(\sin\Theta,\cos\Theta)^T$ in particle and reference-hole rows. Trigonometric functions apply spectrally. The chart preserves normalization and retains signs. The observer uses the signed Slater determinant overlap. Evolution never substitutes a channel solution for a projected solve.

A unit change in one angle replaces $x_i$ by $(-s_i,c_i)$, keeping all spectators. Each real off-diagonal tangent exchanges occupations $10$ and $01$ with the fermionic sign and factor $1/\sqrt2$, again with the spectators' root factors. These $N(N+1)/2$ directions are orthonormal and orthogonal to the root. If $A=U^T\dot\Theta U$, their velocity coordinates are $A_{ii}$ and $\sqrt2\,\mathrm{sinc}(\theta_i-\theta_j) A_{ij}$, where $\mathrm{sinc}(z)=\sin(z)/z$ including its continuous value at zero. The divided difference follows by rotating the two orbitals. Retraction symmetrizes the chart, and distances between chart coordinates bound the length of the affine interpolation in the root metric.

Rotate both Grams by $U$. Define

$$
p_i=s_i^2,\quad q_i=c_i^2,\quad t_i=c_i^3+s_i^3,\quad
z_i=(s_i-c_i)/t_i,\quad a_i=s_i c_i z_i,\quad
j_i=G_{ii}q_i-R_{ii}p_i .
$$

Every untouched spectator contributes $t_i$ to the projected contractions. Divide both sides by $\mathrm{tr}(X^3)=\prod_i t_i$ without forming the product. In the occupation block one obtains

$$
K_{\rm occ}=2\,\mathrm{diag}\!\left(s_i c_i(s_i+c_i)/t_i-a_i^2\right)+2aa^T,\qquad
b_i=(s_i+c_i)j_i/t_i+a_i(z^T j-z_i j_i).
$$

The diagonal term contracts the differentiated orbital with itself. On two different orbitals each overlap with the squared root contributes $a_i$ after rescaling. Distinct coherence directions have disjoint matrix support. For $i<j$,

$$
K_{ij,ij}=\frac{s_i c_j+c_i s_j}{t_i t_j},\qquad
b_{ij}=\frac{G_{ij}(q_i+q_j)-R_{ij}(p_i+p_j)}{\sqrt2\,t_i t_j}.
$$

Thus the projected system has a diagonal plus rank-one occupation block and diagonal coherence block. Each action costs $O(N^2)$, with $O(N^3)$ dense basis changes and $O(N^2)$ storage per stage. These are global contractions. There is no fixed-range cost claim. [Tests](gaussian_test.py) build the signed many-body root explicitly from orbital minors and compare the metric, source, and recovered force against the full Lindblad generator with noncommuting random gain and loss. A separate time-dependent test uses a block exponential as observer. A non-Gaussian state or interaction can require a different representation.
