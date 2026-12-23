# Resolving the 65-site threshold at 0.01

The [initial split comparison](data/new_65_60/a.csv) at 0.01 has raw signed distance 0.0101489393. The primary radius is too large to tell whether the true error reached 1%. Tightening two observer terms gives a radius of 0.0001292427. After a separate $2\times10^{-6}$ numerical guard the [interval](data/phase.csv) is **1.00177% to 1.02802%**. This is a loss on A before the first B channel. The previous A state at 0.00791347 is below 1%. These are analytic estimates with floating-point guards. No submitted MPO is transformed.

## Phase freedom on the reference trajectories

Use the [short-time derivation](../reference/short.md), including its unchanged jump term. Let $n=2m+1$, $M=2m$, and $g(r)=e^{-irX}u$ for the computational word after the trajectory jumps are moved to the start. Work with $0\le r\le s\le t\le0.2$. Only the pure-state projectors of the reference enter the mixture. A real scalar multiple of its vector in the Schrödinger residual can be removed by rephasing that trajectory. The reference density and its principal root are unchanged. In particular this operation permits **no phase adjustment of the submitted signed root**.

For any subset $S$ of edges, write $X_S$ for the product of its XX strings. On the open chain, distinct subsets give distinct words. Thus entrywise magnitudes of $X_Sg(r)$ form a product over edge selections. For distinct $S,T$ these nonnegative vectors have inner product $|\sin(2r)|^{|S\triangle T|}$. Any two distinct singletons, or two distinct pairs, differ on at least two edges. For either collection the squared norm of a sum of vectors bounded entrywise by $a_S|X_Sg(r)|$ with $a_S\ge0$ is at most

$$
\sum_S a_S^2 + 4t^2\left(\sum_S a_S\right)^2.
$$

For the conjugation remainder each term of $[D,[D,X]]$ changes one edge. Its entry is a squared energy difference, at most $4(1.8)^2$. The surrounding diagonal unitaries preserve entrywise magnitudes. A bound on this remainder's integrand on $g(s)$ is therefore

$$
C_D=4(1.8)^2\sqrt{M+4t^2M^2}.
$$

For $F(r)$ in the short-time derivation,

$$
F'(r)=-i e^{-i(s-r)X}[X,[X,D]]g(r).
$$

The residual contains $i\int_0^s(F(r)-F(s))\,dr/2$. Replacing the double commutator in this derivative by its difference from a real scalar identity changes the residual only by a real scalar times $g(s)$. For diagonal Pauli words $P$ with coefficient $c_P$, anticommuting edge set $E_P$ and $q_P=|E_P|$, subtract $\alpha=4\sum_P c_P q_P P(u)$ where $P(u)$ is the eigenvalue on $u$. Expand

$$
[X,[X,D]]-\alpha I=
4\sum_P c_P q_P(P-P(u)I)+8\sum_P c_P P\sum_{\{a,b\}\subset E_P}X_a X_b .
$$

The first term acting on $g(r)$ has norm at most $8t\sum_P |c_P| q_P\sqrt{q_P}$, since $P$ can differ from $P(u)$ only if one or more of its edges is selected, with probability at most $q_P t^2$. The second term groups into pairs. Each field site has one internal pair with total coefficient before the factor eight at most 1.8. Each of $m-1$ interactions adds four cross-site pairs of weight 0.5. Applying the preceding overlap bound gives

$$
C_X=8t[0.8m\cdot2\sqrt2+0.5(m-1)\cdot4\sqrt4]
+8\sqrt{m(1.8)^2+4(m-1)(0.5)^2+4t^2[1.8m+2(m-1)]^2}.
$$

The static vector radius remains $t^3(C_D/24+C_X/12)$ with the new bounds. The jump radius, root conversion and the preservation of the bound under the prescribed random-unitary bath follow as before. At 65 sites and 0.01 these constants are 104.999 and 110.506. The [48 direct comparisons](data/overlap.csv) check the revised radius at five, seven and nine sites including all bath prefixes. Run `python3 -m transition_tdvp.rank_controlled_siip.bath.phase --run` after the paired 65-site probes to regenerate these checks and intervals. Omit `--run` to use the distributed measurements.
