# A second root-only certificate using channel contraction

At a checkpoint let $p_j=X_j^2$. The unsigned canonical-root distance is $d(p,q)=\|\sqrt p-\sqrt q\|_F$. This distance contracts under any trace-preserving completely positive map, including channels between different spaces. Indeed, trace is preserved, and $\operatorname{Tr}\sqrt p\sqrt q$ increases under a channel by joint concavity, isometric dilation and unitary twirling of the discarded system. The argument applies to unnormalized positive inputs by homogeneity in each input of the affinity. For a classical stochastic map the affinity inequality also follows immediately by Cauchy–Schwarz in each output row. [Audenaert et al., Section 3](https://pi.math.cornell.edu/~nussbaum/papers/08-1.pdf) · [Petz](https://doi.org/10.1016/0034-4877%2886%2990067-4)

With the physical channel $\Phi_j$ on interval $j$, the triangle inequality and contraction yield

$$
\|X_m-\sqrt{\rho_m}\|_F
\le 2\|(X_m)_-\|_F+d(p_0,\rho_0)+\sum_{j=1}^m d(p_j,\Phi_j p_{j-1}).
$$

This telescope accounts for every actual stored midpoint, normalization, truncation and accepted repair. The incoming density for each local calculation is the square of that interval's numerical root. Local evaluations do not carry any physical density between intervals. Changing a generator requires ending the interval at the switch. Absolute summation loses cancellation and can overestimate even for a rapidly mixing chain.

## Local Taylor enclosure

For a time-independent generator on this interval form $Q_m=\sum_{k=0}^m h^k\mathcal L^k(p)/k!$ from the incoming numerical $p$. Taylor's integral remainder has integrand $\Phi_s\mathcal L^{m+1}p$ with a nonnegative scalar kernel. Trace contraction on Hermitian inputs therefore gives

$$
\|\Phi_h p-Q_m\|_1\le \eta_m=\frac{h^{m+1}}{(m+1)!}\|\mathcal L^{m+1}p\|_1 .
$$

With $Q_+$ the positive part of $Q_m$, valid local density and root increments are

$$
\delta_\rho=\|X_1^2-Q_m\|_1+\eta_m,\qquad
\delta_d=\|\,|X_1|-\sqrt{Q_+}\|_F+
\sqrt{\eta_m+\operatorname{Tr}(Q_m)_-}.
$$

The second inequality uses Powers–Størmer only on the small Taylor/positivity remainder. It can be much sharper than applying a square root to the entire integration defect. At each endpoint take the smaller of the density-ledger root bound and the accumulated unsigned distances plus a terminal sign term. These are two independent cumulative ledgers. A rejected trial changes neither. The norm of the recurrence and the step cap determine the truncation degree. Even at the maximum degree the last omitted term bounds the remainder. Both the Bernstein proof and this proof use time-homogeneous generators within each interval.

## Two arithmetic implementations

- The dense validation controller uses Hermitian matrix algebra in binary64, an upper bound $\sqrt d\|\cdot\|_F$ for the last omitted term, and a degree cap of 48. Near the pump kernel tiny eigenvalues and their square roots are sensitive to roundoff. Its results are conditional on arithmetic accuracy. The root is always still advanced by the TDVP force and event-specific opening. [Implementation](local_telescope.py)
- The small-ring audit reads the actual binary64 tensor cores as exact dyadic rationals. It contracts them with integer arithmetic on every configuration, verifies exact zero in the even sector, and builds the odd-sector column generator with rational physical rates. Each time interval uses the exact difference of its two stored times. Integer Taylor coefficients and a one-term rational tail bound enclose the short channel action. Every square root uses integer square-root brackets on a $2^{-112}$ grid. Absolute-value distances, terminal negativity and the initial uniform-ensemble error use the same directed brackets. Published decimal upper bounds round upward again. No normalization assumption or floating-point eigensolver enters this bound. This independent *certificate* uses exponential memory in $N$ and never reads a physical reference. The dynamical trajectories being checked used native tensor operations. [Exact evaluator](rational_ring.py) · [Checkpoint results](results/rational_ring)


## Tensor-only refinement on the diagonal ring

Let $b_j$ bound the integral of the Frobenius norm of a physical Bernstein defect on interval $j$, including tensor truncation remainders. For the odd stochastic semigroup the maximum column sum of the channel is one. The maximum row sum is at most $e^{ch}$ for $c=N(1-\alpha)$: the triple update is doubly stochastic, and the maximal surplus row rate of one absorption clock is $1-\alpha$. The induced Euclidean norm therefore satisfies $\|\Phi_s\|_2\le e^{cs/2}$. Duhamel bounds the local endpoint density difference in Frobenius norm by $e^{ch/2}b_j$. This statement uses the full physical defect, including directions outside the variational frame.

If the stored roots have certified positive lower bounds $l_0,l_1$ on the invariant odd support, the no-clock-event contribution gives $\sqrt{\Phi_h(X_0^2)}\ge l_0e^{-Nh/2}I$ there. The two-sided Sylvester equation for a difference of positive roots then gives the local unsigned-root increment

$$
\delta_d\le\min\left(\sqrt{\delta_\rho},\ \frac{e^{ch/2} b_j}{l_1+l_0e^{-Nh/2}}\right).
$$

Sum these bounds starting from the stored seed's certified root error. This avoids explicit short-time channel evaluation and uses native contraction receipts throughout. Ordinary floating-point norms and interval sign diagnostics still carry the arithmetic assumptions in the main certificate. [Contraction-only calculation](ring_telescope.py)
