# A short-time reference bound for the interacting chain

For the signed error to the split reference, add the following radius and the separate numerical guard at each measured time.

This calculation concerns the observer only, for the [open-chain terms](../../dynamical_markov/model.py) at $V=0.5$, $N=2m+1$, $m\ge 2$. It tightens the [earlier argument](../../scaling_adaptive_siip/reference.md) by retaining jump times and using norms on the states that actually occur in the split.

## Static splitting error on each trajectory

Write $X=\sum_e X_e$ for the sum of nearest-neighbor XX strings. Write $D$ for the diagonal fields of strength 0.8 on odd-index sites and the ZZ interactions of strength 0.5 between successive field sites. The rate-0.15 jumps are unitary $X_e$. Move the jumps to the start of each trajectory. The resulting basis word is $u$, and the diagonal operator at time $s$ is $D+\Delta(s)$, conjugated by the jumps still to come. Subtract the scalar $\Delta(s,u)$ evaluated at $u$ to fix a phase.

Compare to $e^{-isD/2} e^{-isX} e^{-isD/2}u$. Put $g(s)=e^{-isX}u$. Removing the outer diagonal rotation and the phase from the inner one, the Schrödinger residual for the static part is

$$
\left(X-e^{isD/2}Xe^{-isD/2}-\tfrac12(D-D(u))\right)g(s).
$$

Expansion through first order in the conjugation gives a remainder bounded by $s^2 C_D/8$. Each $X_e$ anticommutes with one field and either one or two interactions. Summing the squared coefficient sums times four gives

$$
\|[D,[D,X]]\|\le C_D=8[(m-2)1.8^2+2(1.3)^2].
$$

For $F(r)=e^{-i(s-r)X}[D,X]e^{-irX}u$, the identity $(D-D(u))g(s)=-i\int_0^s F(r)\,dr$ cancels the linear term up to an integral of $F(r)-F(s)$. Its contribution is at most $s^2 C_X/4$ when $\|F'(r)\|\le C_X$. A diagonal Pauli word $P$ anticommuting with the edge set $E$ of size $q$ has

$$
[X,[X,P]]=4P\left(\sum_{e\in E}X_e\right)^2 .
$$

The squared sum commutes with $e^{-irX}$. Applied to $u$, it has a coefficient $q$ on $u$ and a coefficient two on each of $\binom{q}{2}$ distinct words, since the path is open. Thus the norm of the double commutator on $g(r)$ is $4\sqrt{3q^2-2q}$. Using $q=2,4$ gives the state-dependent bound $C_X=4[0.8m\sqrt8+0.5(m-1)\sqrt{40}]$. Integration gives a vector error at most $S=t^3(C_D/24+C_X/12)$.

## Jump error

Telescope $\Delta(s)$ one remaining flip at a time. The probabilities in $g(s)$ are independent selections of edges with probability $\sin^2s$, since distinct subsets generate different words. For one flip let $c_e$ sum the absolute strengths of the changed diagonal strings anticommuting with edge $e$. Each string changes by twice its coefficient, and subtracting its value on $u$ costs at most a further factor two when an odd number of its edges is selected. Thus its combined pointwise contribution is bounded by $4\sum_e c_e I_e$ for selection indicators $I_e$.

Two central edges have weights at most 1.8 and four neighboring edges at most 0.5. Hence $\sum c_e^2\le7.48$ and $\sum c_e\le5.6$. Taking the second moment, **including the cross terms**, gives an instantaneous norm bound of $4s\sqrt{7.48+5.6^2t^2}$. A jump at $\tau$ contributes only until $\tau$, giving $2\tau^2\sqrt{7.48+5.6^2t^2}$. The number of jumps is Poisson with mean $\mu=0.15(N-1)t$. Conditional on the count, the unordered jump times are independent uniforms. Consequently

$$
\mathbb E\left(\sum_j\tau_j^2\right)^2=t^4(\mu/5+\mu^2/9).
$$

Duhamel's inequality and the mean-square triangle inequality bound the vector error. Passing to pure projectors costs at most $\sqrt2$. Joint concavity of $\mathrm{Tr}(\sqrt{\rho}\sqrt{\sigma})$ bounds the squared root distance of mixtures by the mean squared distance on those projectors. The resulting reference radius is

$$
\delta=\sqrt2\left[S+2t^2\sqrt{7.48+5.6^2t^2}\sqrt{\mu/5+\mu^2/9}\right].
$$

Applying the same random unitary bath to both densities preserves the bound. The [short-time checks](data/small.csv) compare to principal roots at 5, 7 and 9 sites at two times through .04 and all completed bath prefixes. The numerical guard remains separate. These checks use floating-point arithmetic and give no long-time accuracy claim.
