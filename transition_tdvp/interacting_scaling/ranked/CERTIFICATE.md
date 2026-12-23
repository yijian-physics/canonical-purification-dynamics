# Independent signed-root enclosure for the screened 17-site run

The frozen ranked run at $V=0.5$ meets the 1% target through $T=2$ with an upper bound of **0.722807%** over all 3,142 graded states. The largest common-clock bound is 0.409128%, and the terminal bound is 0.054839%. These are upper bounds. Actual errors may be smaller. The norm inequalities below are exact in exact arithmetic. The implementation uses double precision, the study guard $2\times10^{-6}$ in root norm, and an extra identity-path allowance of $10^{-8}$. There is no directed-rounding guarantee.

The comparison was developed after the solver ran. The original `logs/tuned-s17v0.5.json.gz` still says `inconclusive` because that run had no dense reference. `audit.py` applies the independent enclosure and updates the grade in `scores.csv`. Neither observer nor tighter solver feeds back into the trajectory.

## Coverage

There are 2,887 physical operation endpoints, beginning with 17 independent initial bit flips of probability 0.30. `verify17.init` replays the frozen opening from vacuum and checks every one of 16 accepted prefixes per site against the product positive root. Its changing site has diagonal $(\sqrt{1-p},\sqrt p)$ with $p=(1-e^{-2u})/2$ at exposure $u$. Earlier sites are fully mixed to the prescribed 0.30 probability and later sites remain in vacuum. Each replay endpoint must match its archived MPO within $10^{-12}$ in Frobenius norm. This covers 272 scores.

The remaining 82 intervals have length $h\le0.025$, with one continuous spin evolution followed by all 17 X refreshes and all 17 Z refreshes. Each of these 2,870 operations took exactly one accepted step. The audit checks this count from the original solver logs and matches every score by time and index. The common clocks use the final Z refresh. The actual worst bound occurs before refresh at $t=0.325$ (zero-based physical operation 507).

## An independent density tube

Let $D=2^{17}$ and $f(A)_P=\operatorname{Tr}(PA)$ for unnormalized Pauli strings. Then $\|f(A)\|_2=\sqrt D\|A\|_F$. `density.py` evolves an independent TT for $f(\rho)$ starting from local $(1,0,0,0.4)$ tensors. Only the recorded residual probe reads the candidate. `witness.rails` constructs a real MPO for the continuous density generator from the original terms. A Hamiltonian product acts by twice the imaginary part of its left multiplication in the real Pauli coordinates. Each Hermitian unitary jump contributes conjugation minus identity. Thus the continuous semigroup is contractive in this Euclidean norm, since the Hamiltonian superoperator is skew-adjoint and the dissipative part negative semidefinite. A bound $M$ on $\|\mathcal L\|$ is twice the sum of absolute Hamiltonian coefficients and jump rates for these unit-norm products.

For one interval start with the computed density vector $T_0$. With $a=hM$, form

$$
T_j=\frac{h}{j}\mathcal L T_{j-1}+\Delta_j,\qquad
\|\Delta_j\|\le d_j.
$$

Each term is rounded at tolerance $10^{-10}$ and added to a running sum rounded at $10^{-9}$, with bond cap 48. The norm of the latter rounding at term $j$ is bounded by $e_j$. Right QR followed by left-to-right SVD makes the discarded directions orthogonal at successive cuts, so the recorded rounding cost is the square root of the sum of discarded squared singular values, including cap losses. The running sum does not enter the next term.

To control truncation of the series even with inexact terms, set $q(s)=\sum_{j=0}^k(s/h)^j T_j$. Direct substitution gives

$$
q'(s)-\mathcal L q(s)=\sum_{j=1}^k\frac jh(s/h)^{j-1}\Delta_j-(s/h)^k\mathcal L T_k.
$$

Duhamel's formula and contraction bound the endpoint discrepancy from exact evolution of $T_0$ by $\sum_j d_j+a\|T_k\|/(k+1)$. This last term also bounds the exact-series tail when all $\Delta_j=0$. The implementation conservatively charges $e^a d_j$ for each term innovation and charges each sum rounding once. It stops when the tail estimate falls below $10^{-9}$ or at order 20, always adding the tail. Therefore the scaled density error radius increases by

$$
\delta=\sum_{j=1}^k(e_j+e^a d_j)+a\|T_k\|/(k+1).
$$

With $b=e^{-2h}$ each refresh acts diagonally by $(1,1,b,b)$ or $(1,b,b,1)$ on one site. These are contractions with no rounding of bonds. The same cumulative $\epsilon=\sum\delta$ applies to every partial refresh. Its final value is $2.42396\times10^{-4}$ in scaled density coordinates.

## Certifying the sign and transferring the residual

Let $Y$ be the candidate, $A=\sqrt D\,Y$. Real local Pauli coordinates ensure Hermiticity. We need a positive definite left weight $Q$ for which $\|I-QA\|_{\rm op}\le r<1$. `weighted.estimate` groups the physical sites in consecutive blocks of four, retaining the shorter last block. Exact QR and SVD gauge changes give block slices $Z_i[a,b]$. From the leading virtual path take $p_i=\operatorname{Tr}(Z_i[0,0])/|\operatorname{Tr}(Z_i[0,0])|$ and

$$
H_i=\operatorname{Herm}(\overline{p_i} Z_i[0,0]),\quad
Q_i=H_i^{-1}/\sqrt{D_i},\quad Q=\bigotimes_i Q_i.
$$

Each $H_i$ must be positive definite. Here $D_i$ is the Hilbert dimension of the block. The scalar product of nonnegative transfer matrices $L_i[a,b]=\|H_i^{-1}Z_i[a,b]\|_{\rm op}$ sums all products of path norms. The leading path in $QA$ contributes $(\prod_i p_i) I$ up to a measured correction. The triangle inequality then gives the implemented radius

$$
r=L_1\cdots L_m-1+|\prod_i p_i-1|+10^{-8}.
$$

`phase.py` checks the allowance over every snapshot. Writing $U_i=H_i^{-1}Z_i[0,0]$, the correction is at most $|\prod_i\|U_i\|-1|$ plus the telescoping norm bound for $\bigotimes_i U_i-(\prod_i p_i)I$. The maximum combined correction was $4.45\times10^{-15}$ or less. The minimum block eigenvalue was 0.09007, the largest phase deviation below $5.56\times10^{-16}$ and the local imaginary Pauli norm zero. All 2,870 radii used width four and were at most 0.579.

Since $QA$ is similar to the Hermitian $Q^{1/2} A Q^{1/2}$, its spectrum is real and lies within $r$ of one. Thus $Y$ is positive definite by congruence. Let $R=\sqrt{\rho}$, $X=Y-R$ and $F=Y^2-\rho=YX+XR$. In the left eigenbasis of $Y$ and right eigenbasis of $R$, all denominators are $y_i+r_j\ge y_i>0$. Consequently

$$
\|X\|_F\le\|Y^{-1}F\|_F
=\sqrt D\,\|(QA)^{-1}QF\|_F\le
\frac{\|f(QF)\|_2}{1-r}.
$$

For inexpensive contractions `probe.product` constructs a separate invertible single-site product $W$ from the leading local operator-space Gram vectors. `witness.square` converts the physical MPO to normalized Pauli coordinates and multiplies with a factor $\sqrt2$ per site to produce $f(Y^2)$. Compute $d=\|f(W(Y^2-\hat\rho))\|_2$ directly by TT difference, $s=\|QW^{-1}\|_{\rm op}$ and $p=\|Q\|_{\rm op}$ by products of small block norms. The final graded quantity is

$$
\frac{s d+p\epsilon}{1-r}+2\times10^{-6}.
$$

Here $p\epsilon$ covers the unknown density, including every preceding step. `signed.json.gz` retains $d,s,p,r,\epsilon$ as `weighted,s,p,gap,error`. At the worst point these were 0.002121964, 1.636745, 3.903365, 0.492725 and 0.000049314. The independent tighter run (cap 112 and halved tolerances) differed by at most 0.1041% across 2,887 endpoints. That comparison serves only as a consistency check.

## Cost and provenance

Solver wall time was 56.253 s, CPU time 40.319 s and peak process RSS 106.58 MiB. The individual call clocks include snapshot I/O. `converge.py` moves that measured cost to the observer total.

| Observer stage | Archive | Wall seconds |
|---|---|---:|
| Capture and event accounting | `logs/tuned-s17v0.5.json.gz` | 6.843 |
| Independent density and probe | `density48.txt` | 168.434 |
| Signed bound and initialization checks | `signed.json.gz` | 134.679 |
| Hermiticity and path check | `phase.json` | 11.418 |
| Total | `scores.csv` | 321.374 |

The original density trace contains, in order, zero-based segment, time, increment, accumulated radius, weighted spin-end residual and cumulative wall seconds. Every printed weighted residual is independently recomputed in `verify17.py`. The first density run did not save CPU or RSS. A separate consistency run, `density_check.json`, recorded those measurements and checked every archived density against recomputation within $10^{-10}$. It took 125.704 s, outside the first grade. The audit matches all 82 increments, accumulated radii and probe values. Pilot budgets, convergence and repeat measurements are separate from the first grade.
