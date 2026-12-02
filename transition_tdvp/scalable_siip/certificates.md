# Signed global accuracy checks

Write $d(p,q)=\|\sqrt{p}-\sqrt{q}\|_F$ for positive operators. Trace preservation and monotonicity of the affinity ${\rm Tr}(\sqrt{p}\sqrt{q})$ imply $d(\Phi p,\Phi q)\le d(p,q)$ for a quantum channel. The sign-sensitive endpoint error $\|Y-\sqrt{\rho(t)}\|_F$ also detects a wrong branch, including $Y=-\sqrt{\rho(t)}$, for which the square is unchanged. [Contractivity derivation](../root_only_certified/local_telescope.md) · [Tests on wrong signs and arbitrary complex roots](test_control.py)

## From one checked numerical square to the whole path

Suppose $X$ at time $s$ has signed upper bound $E_s$. Write $H=(X+X^\dagger)/2$ and $a=\|X-H\|_F$. For $\rho=\rho(s)$,
$$
d(XX^\dagger,\rho)\le \sqrt{2}\,a+\||H|-\sqrt\rho\|_F
                  \le \sqrt{2}\,a+E_s .
$$
For the first inequality, Hermitian dilation and Hilbert–Schmidt Lipschitz continuity of absolute value give $\|\sqrt{AA^\dagger}-\sqrt{BB^\dagger}\|_F\le\sqrt{2}\|A-B\|_F$; apply this with $A=X,B=H$. For the second, $|H|-H$ is positive, so taking the absolute value of $H$ can only improve its distance to a positive target. Hermitian projection contracts the distance to that target. This argument accommodates finite compression and signed input. [Factor inequality](../vacuum_spatial_tdvp/observers.md)

For a proposed $Y$, let $[\ell,u]$ enclose $\|Y-\sqrt{\Phi_h(XX^\dagger)}\|_F$. The interval
$$
[\max(0,\ell-E_s-\sqrt2a),\ u+E_s+\sqrt2a]
$$
then covers its true signed error. Intersect intervals obtained independently from the previous accepted endpoint and, where enabled, the specified initial state at zero. Physical time homogeneity makes the long initial-anchor check valid. That option uses model-specific channel information and can be substantially tighter than summing incremental upper bounds. It computes a comparison from an anchor, never overwriting the numerical trajectory. Nonfinite or inverted bounds cannot authorize an endpoint. A rejection rolls back the prior and state. [Coherent gate](control.py)

## Checks that fit within a fixed budget

- **Ring.** Apply uniformization or a bounded-degree short-time polynomial to the incoming numerical square. Measure the endpoint square defect and every coefficient defect, including truncation and the tail. Stochastic contraction or a nonzero support gap transfers this to a Hellinger error. Charge the sign of the stored endpoint directly. The outward variant contracts stored binary64 entries as dyadic rationals, uses integer bounds for every required TT norm, and encloses the physical rate and the exponential. Its branch checks enumerate small physical blocks with explicit budgets. It certifies the stated mathematical model for the actual stored tensors. [Derivation, costs and controls](ring.md) · [Outward arithmetic](ring_rational.py)
- **Pump.** Fit a positive Gaussian witness $G$ to the *numerical* root. The finite gain channel acts on its covariance in polynomial time. Principal-angle determinant overlaps give the distance of the next fitted witness to the positive root of the previous witness's image. Sum these distances by contractivity and add the signed numerical-root-to-witness distance at the endpoint. Charge the witness's own spatial construction error. Windowed checks reuse an earlier accepted fit with its existing allowance. The witness never supplies the state of the physical integrator. [Equations](pump.md) · [Implementation](pump_certificate.py)
- **Either coherent model.** If $P$ is a selected subspace and a positive density $q$ has omitted mass $m={\rm Tr}[(I-P)q]$, replacing its root by $\sqrt{PqP}$ costs at most $\sqrt{2m}$ by the dilation inequality with $A=\sqrt q,B=P\sqrt q$. For the pump's low-particle block, raising jumps cannot return probability from larger particle numbers. The calculation retains the full loss on the block boundary and bounds trace lost through the upper shell. The low-hole subspace is invariant under gain, so the initial omission can be charged before the channel. A Taylor remainder from trace-norm contraction and $\|\mathcal L\|_{1\to1}\le4(N-1)$ bounds the finite approximation on these blocks. Its negative computed mass and the remainder enter a square-root allowance. The signed distance to this block root includes all the stored MPO weight outside the block. [Sector channel](sector_channel.py)
- **S120.** The exact finite Schur channel on a supplied square is a bounded-bond map. A counting contraction gives the mass in every excitation shell. Choose whole shells in each parity subject to a maximum *block dimension*, measure the omitted trace, and take square roots only inside the two selected blocks. For parity $U$ and $q=XX^\dagger$, affinity concavity gives $d(q,(q+UqU)/2)\le d(q,UqU)/\sqrt2\le\|X-UXU\|_F$. This charges the pinching even on parity-leaking numerical input. The missing row, column and opposite-parity weights of $Y$ give a union upper bound and a maximum lower bound on its squared distance outside the blocks. At late times a separate stationary check measures $Y-I/\sqrt{2^N}$ and bounds the exact finite-time root's distance to this stationary root using the physical off-diagonal channel and a Sylvester denominator. [Implementation and block selection](spin_enclosure.py) · [Finite-time stationary comparison](../coherent_long_time/spin.md)

The coherent methods evaluate these inequalities using binary64 contractions and eigensolvers. Charging the computed negative mass from a small block does not enclose all numerical roundoff. Across 662 independent small-chain scores for the shared coherent gate, the largest observed excess over a computed endpoint upper bound was $5.74\times10^{-13}$. The model journals distinguish these bounds from the ring's outward-arithmetic certificates and from independent observed errors. Dense references are confined to offline diagnostics, except that a user-specified opening window or a bounded symmetry block can happen to span the entire small model. At large size the cap is enforced **before** enumeration of any shell.

## Between accepted times

The default guarantee covers all accepted endpoints. Continuous mode specifies the chord $Y(s)=(1-s)X_j+sX_{j+1}$ in physical operator space, including its actual normalization along that chord. If $\|\mathcal L\rho\|_1\le M$ and the step width is $h$, Powers–Størmer bounds the exact root's displacement over a physical duration $u$ by $\sqrt{Mu}$. Convexity and Jensen's inequality then give
$$
\sup_s\|Y(s)-\sqrt{\rho(t_j+sh)}\|_F
 \le \max(E_j,E_{j+1})+\sqrt{Mh/2}.
$$
Here $M=4(N-1)$ for the pump and $M=8(N-1)+4$ for S120. For the ring, no-event survival yields the same displacement form with $M=N$. This conservative guarantee can require $h=O(\epsilon^2/N)$. On the three-site S120 sanity check the continuous ceiling was 0.004473 through $4\times10^{-6}$, compared with independently observed endpoint errors below $5.56\times10^{-7}$. The long-time bounds quoted in the report are endpoint guarantees. [S120 interpolation experiment](results/guard/continuous_short.json.gz) · [Ring segment bounds](results/ring_segments.csv)
