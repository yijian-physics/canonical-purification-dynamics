# A projected Sylvester solver for the canonical root

The unknown is a **matrix** $Y_\star=\sqrt{\rho}$, represented by a real matrix product operator (MPO). Its vectorization is the canonical purification. We seek the positive branch of $Y^2=\rho$ with $\|Y\|_F=1$. The spatial S-II-P implementation exploits three properties of this problem.

1. A single Pauli channel admits a small Kraus Gram matrix. This supplies a predictor even when the rank increases.
2. Keeping all tensors outside a one-site or two-site window fixed turns the Newton equation into a projected Sylvester equation. Two-site updates can open new bond sectors.
3. The full noisy density matrix has a simple MPO representation for a pure MPS input. After one pass over the noise events, we can revisit the root against this fixed source. Near complete $Z$ dephasing we can even start directly from the diagonal limit.

The updates enforce symmetry and normalization. **Positivity of the iterate remains unproved.** A numerical solution of the projected equation can differ from the principal root. This distinction matters for cross-copy observables, which can depend on the signs of the eigenvalues of $Y$.

## 1. Representation and source

Take the even ground state of $H=-\sum_i X_iX_{i+1}-\sum_i Z_i$ with open ends. Write $\psi_D$ for the prepared, normalized MPS and $D$ for its bond cap. The clean input and the root have separate truncation budgets.

| Sites $N$ | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| Standard clean cap $D$ | 16 | 18 | 22 | 26 |

[Input preparation](../prepare.py) uses even-sector two-site DMRG and independently checks the norm, parity and energy. For $N\leq12$ the root solver takes a separate path through an even-sector eigensolve and SVD. The forward calculation first compresses the projector $\psi_D\psi_D^\dagger$ from bond at most $D^2$ to the root cap $\chi$. This can introduce error already at zero noise.

On every site apply $\mathcal E_{P,p}(B)=(1-p)B+pPBP$, where $P=X$ or $Z$ and $0\leq p\leq 1/2$. The target at the end of the layer is

$$
\rho_D=\mathcal E_{P,p}^{\otimes N}(\psi_D\psi_D^\dagger).
$$

For a real clean tensor $A^s$, let $B^{st}=A^s\otimes A^t$. The source tensor is $(1-p)B^{st}+p B^{1-s,1-t}$ for $X$, and $(1-2p)^{[s\ne t]}B^{st}$ for $Z$. Contracting these tensors is exact **for the prepared input**. Their use during refinement removes any dependence of the *source* on accumulated error in the forward root. The starting iterate can still affect the result.

Store the root tensors in site order with shape $(\chi_L,4,\chi_R)$ and physical index $2s+t$, ket first. The two independent even parities survive $Z$ noise. Under $X$ noise the conserved parity is the product of the two copy parities. Transposition exchanges copies. In the $Z$ calculation, virtual sectors 01 and 10 come in matched pairs, so a truncation keeps both partners or discards both. The 00 and 11 sectors split by transpose sign. The historical $X$ initializer uses the orthonormal operator basis $(I,Z,X,iY_{\rm Pauli})/\sqrt{2}$, with both parity and transpose sign diagonal. It writes its checkpoints in the same physical basis as the other solvers.

## 2. Predicting the change from one channel

For an exact incoming root $Y=\sqrt{\sigma}$ and Kraus operators $K_a$, form

$$
G_{ab}=\operatorname{Tr}(\sigma K_a^\dagger K_b),\qquad
T=\sum_{ab}(G^{-1/2})_{ab} K_aY K_b^\dagger.
$$

Use the inverse on the support. The trial center represents $T/\|T\|_F$. The filter acts on the doubled physical site, so it requires no bond growth. It is generally nonunitary. For our two Kraus operators $\sqrt{1-p}\,I$ and $\sqrt p\,P$,

$$
G=\begin{pmatrix} 1-p & m\sqrt{p(1-p)} \\ m\sqrt{p(1-p)} & p \end{pmatrix},
\qquad m=\operatorname{Tr}(Y^2 P).
$$

Parity sets $m=0$ for $X$, giving $T=\sqrt{1-p}\,Y+\sqrt p\,XYX$. For $Z$ the magnetization matters. Set $d=\sqrt{p(1-p)(1-m^2)}$. The identity $\sqrt G=(G+dI)/\sqrt{1+2d}$ yields, up to a positive scalar for nonsingular $G$,

$$
T\propto (1-p)(p+d)Y+p(1-p+d)ZYZ-p(1-p)m(ZY+YZ).
$$

This is the expression evaluated in the two-site window. The implementation floors $d^2$ at $10^{-16}$ for numerical stability.

### A bound for the predictor with exact input

Let $R=[K_1Y,\ldots,K_mY]$, $A=R^\dagger R$, $B=G\otimes\sigma$ and $Y'=\sqrt{RR^\dagger}$. The marginals of $A$ are $G$ and $\sigma$, hence $\operatorname{supp} A\subseteq\operatorname{supp} B$. Since $Y\sigma^{-1/2}Y=Y$, we have $T=RB^{-1/2}R^\dagger$. Expansion gives

$$
c^2-1=\|B^{-1/4}(A-B)B^{-1/4}\|_F^2,\qquad c=\|T\|_F.
$$

Also $\operatorname{Tr}(TY')=\operatorname{Tr}(A^{3/2}B^{-1/2})\geq1$. Indeed, in eigenbases of $A,B$ use weights $b_j|\langle u_i|v_j\rangle|^2$ for $b_j>0$. The ratio $a_i/b_j$ has mean one, so its $3/2$ moment is at least one. Thus

$$
\|T/c-Y'\|_F\leq\sqrt{2-2/c}.
$$

The predictor is exact when $A=B$, including a pure incoming state. To see the coding connection, compare the $ab$ blocks of $A$ and $B$ and multiply on both sides by $Y^{-1}$ on its support. The equality becomes $\Pi K_a^\dagger K_b\Pi=G_{ab}\Pi$, the Knill–Laflamme condition on the support projector $\Pi$ of $\sigma$. Here the support concerns one incoming state. A CFT code would instead specify a low-energy subspace of the clean Hamiltonian. The predictor inequality assumes an exact positive incoming root and an unrounded predictor. Subsequent signed corrections and SVD truncations require independent checks.

## 3. Projecting the Sylvester equation

In a mixed canonical gauge the left and right block operators $L_a,R_b$ are Frobenius-orthonormal. For a window of $h=1$ or $2$ sites, put $d_h=2^h$ and define the linear isometry

$$
\mathcal T z=\sum_{a,b}\sum_{s,t=0}^{d_h-1}
z_{astb}\, L_a\otimes |s\rangle\langle t|\otimes R_b.
$$

Let $Y=\mathcal T z$ and $M(u,v)=\mathcal T^\dagger[(\mathcal T u)(\mathcal T v)]$. The entries of $M$ follow from ordinary matrix multiplication on the window and the two exterior triple overlaps, e.g. $E_{iac}=\operatorname{Tr}(L_i^\dagger L_aL_c)$. This avoids building the full $Y^2$. The real transpose of a local tensor includes the signed permutation on its virtual legs. For symmetric trial tensors, $M(v,z)$ is the induced transpose of $M(z,v)$.

In the forward pass, visit the sites in ascending order. At site $j$ use a window containing $j$ and its left neighbor, using the first pair at the left edge. With incoming center $a$, the local target is $b=\mathcal E_{P_j,p}(M(a,a))$, because the channel acts inside the window. Normalize the trial center from §2. In the endpoint passes, start from the current center and use $b=\mathcal T^\dagger\rho_D$ computed from the clean tensors in §1.

Expanding $(Y+\mathcal T v)^2$ and dropping the quadratic increment gives the damped Newton equation

$$
M(z,v)+M(v,z)+\lambda v=b-M(z,z).
$$

The unweighted projected anticommutator is self-adjoint in the symmetric subspace. The code uses matrix-free MINRES and $\lambda=\text{shift}\,\max(10^{-16},\langle z,M(z,z)\rangle)$. Forward triple environments are rescaled by common positive scalars on both sides of the projected equation. Endpoint contractions retain the physical scale. Update $z\leftarrow(z+\alpha v)/\|z+\alpha v\|_F$, then split with a symmetry-resolved SVD and move the orthogonality center. One-site passes cannot grow a bond. A two-site pass can change the Schmidt spaces and ranks up to $\chi$.

A pass traverses the chain once. Reverse both the root and the source for the next pass. The reference runs use ordinary Schmidt ordering, no radial rescaling, and one Newton update at each endpoint window. The Krylov iteration counts below are ceilings, with relative tolerance $2\times10^{-5}$. A capped Krylov solve can be inexact. The unweighted update rejects nonfinite step norms and norms above 1.5, and stops below a small step threshold.

### Forward schedules

| Branch | Start and cap | Passes | Shift | $\alpha$ | Krylov cap |
|---|---|---|---:|---:|---:|
| $X$, $p=.25$ | Clean projector, 24 | Forward, up to 3 corrections per event | .006 | 1 | 10 |
| $X$, baseline | Forward result, 24 | 2 two-site | .010 | 1 | 12 |
| $X$, main | Reflected baseline recompressed to 32 | 4 one-site | .012 | .8 | 10 |
| $X$, alternative | Same baseline, 32 | 2 two-site | .010 | 1 | 12 |
| $Z$, $p=.10,.25$ | Clean projector, 48 | Forward, up to 3 corrections per event | .010 | 1 | 8 |
| $Z$, main | Forward result, 48 | 4 two-site, reflect and recompress before passes 1 and 3 | .050 | .85 | 10 |
| $Z$, $p=.25$ check | First main endpoint pass, reflected and recompressed to 56 | 3 one-site | .035 | .7 | 9 |

The $X$ alternatives branch from a common baseline. The $Z$ check branches before the remaining three main passes. These comparisons diagnose sensitivity to numerical choices and are statistically dependent.

## 4. Strong $Z$ noise and the choice of test tensors

For an even bit string $x$, write $a_x$ for the positive clean amplitude in the $Z$ basis. Set $A_0=\operatorname{diag}(a_x)$, $t=1-2p$, and $(K_t)_{xy}=t^{|x\oplus y|}$ on this support. Then $\rho=A_0 K_t A_0$ and the root at $t=0$ is $A_0$. A diagonal perturbation $\delta Y_{xx}=a_x f_x$ has squared norm $\sum_x a_x^2 f_x^2$, whereas the unweighted Sylvester form is

$$
\langle\delta Y,A_0\delta Y+\delta YA_0\rangle=2\sum_x a_x^3 f_x^2.
$$

The extra amplitude favors configurations that can be atypical under the Born distribution. Introduce $H_w=\bigotimes_i\operatorname{diag}(1,\sqrt w)$ and $\mathcal W(B)=H_wBH_w$. The weighted form replaces $a_x^3$ by $a_x^3w^{|x|}$. A practical prescription chooses $w$ so the normalized distribution $Q_w(x)\propto a_x^3w^{|x|}$ matches the mean number of down spins under $P(x)=a_x^2$. Indeed,

$$
\frac{d}{d\log w}D_{\rm KL}(P\Vert Q_w)
=\mathbb E_{Q_w}|x|-\mathbb E_P|x|,
\qquad
\frac{d^2}{d(\log w)^2}D_{\rm KL}(P\Vert Q_w)
=\operatorname{Var}_{Q_w}|x|.
$$

A three-copy clean contraction gives $w\simeq2.08$ to $2.10$ for $N=32$ to $256$. The production runs fix $w=2.10$. Matching this one statistic motivates the weight near the endpoint. It does not control the full distribution or the error at finite $t$.

### Weighted projection and bounded step

The Petrov–Galerkin test tensors are $\mathcal W\mathcal T$. Use

$$
F(z)=\mathcal T^\dagger\mathcal W(Y^2-\rho_D),\qquad
J(z)v=\mathcal T^\dagger\mathcal W\big(Y\mathcal T v+(\mathcal T v)Y\big).
$$

The exact root remains a zero. At finite cap the projected zero can shift. The metric enters the **test contraction only**. Each site contributes $(1,\sqrt w,\sqrt w,w)$ in physical order, multiplied on the source side by $(1,t,t,1)$. Measurements use the ordinary normalized root. The source contraction keeps the two clean bond indices separate.

Weighting generally breaks self-adjointness. For $s=\langle z,\mathcal T^\dagger\mathcal W(Y^2)\rangle>0$, solve approximately

$$
(J/s+0.025 I)v=-F/s.
$$

Use one GMRES cycle of at most eight iterations with relative tolerance $2\times10^{-5}$. Set $\alpha=\min(0.8,0.04/\|v\|_F)$ for nonzero $v$. Symmetrize $z+\alpha v$, normalize, and move the center as before. The code checks the signs of the two scalar overlaps and rejects nonfinite norms. No reference correlator, CFT dimension or entropy appears in either linear system.

### Initialization and continuation

At $p=.48$ use $u=\min(.82t,.98/\sqrt N)$ and compress the even-sector symmetric seed

$$
Y^{(0)}\propto\tfrac12 A_0+\tfrac14(A_0K_u+K_uA_0).
$$

The clean MPS sign is fixed by the all-zero amplitude. A virtual bit tracks the parity of mismatches. This seed is a heuristic approximation at nonzero $t$. For the $N=256$ input sensitivity test, the seed still uses $D=26$ while the source uses $D=36$. The main continuation reuses the current root at each new noise strength, while rebuilding the target from the original clean MPS. It does not compound the channels.

| $p$ in order | Two-site passes | One-site passes at cap 48 | One-site passes at cap 32 |
|---:|---:|---:|---:|
| .480 | 4 | 4 | 2 |
| .450 | 4 | 2 | 2 |
| .430 | 1 | 0 | 0 |
| .415 | 1 | 0 | 0 |
| .400 | 4 | 4 | 4 |

Stop at the target row for $.48,.45,.40$. The intermediate rows are bridges in this schedule. Use the continuation driver to reproduce it. The standalone fixed-$p$ control has different default damping and iteration counts. A restart after a pass preserves the oriented tensors, symmetry labels and pass count. The code checks the schedule signature and reverses the clean input for odd pass counts. Reuse the same clean tensors when resuming.

## 5. Measurement, cost and limits

For the full uniform layer, spatial reflection $\mathcal R$ is an exact symmetry. The stage outputs store the root before the final projection. The main measurements use

$$
Y_+=\frac{Y+\mathcal R Y}{\|Y+\mathcal R Y\|_F}.
$$

The direct sum can double the working cap. Reflection followed by recompression during a run is a different operation. Compare state displacements before the final projection with both states in the same orientation. Compare observables after projection, using the same geometry and normalization for every size.

At fixed window width the dense projected-product cost per Krylov action scales as $O(\chi^4)$. A full pass caches $O(N(\chi^3+\chi D^2))$ right-environment entries. The forward, endpoint and weighted solvers can retain every $B$th right environment and regenerate each intervening block just before use, reducing the factor $N$ to $O(N/B+B)$. It uses $B=16$ in low-memory mode or, in the weighted solver, for source bonds above 26. During a left-to-right sweep the right cut moves monotonically. The suffix beginning there is unmodified, so regenerating a block in the same order gives the original environment. A forward window can request the same cut twice. The cache holds that cut until it advances. This changes the contraction schedule without adding a bond truncation. Linear cost in $N$ for fixed caps and fixed pass counts leaves open the cap required at fixed accuracy.

Check both the physical marginal $Y_+^2$ and genuine cross-copy observables. For $Z$ noise, the physical $XX$ correlation must equal $t^2 C_0$ and a physical $Z$ string must retain its clean expectation. The former relative check becomes ill-conditioned near $p=1/2$. Compare against different clean bonds, root caps and initializations, examine the last-pass displacement, and check the independent bounds in [the physics note](physics.md). Agreement of these diagnostics is useful evidence. Global accuracy and the infrared interpretation require separate arguments.

## 6. Code map

Paths below are relative to the solver directory.

| Source | Task |
|---|---|
| `fastgs.py` | Prepare the clean MPS by alternating even-sector DMRG passes |
| `block.py` | Forward window, packed products, Gram predictor, MINRES |
| `labels.py` | Virtual charges, replica exchange, paired SVD truncation |
| `refine.py`, `simulate.py`, `local.py` | Fixed-source sweeps and reflection schedule |
| `xb/run.py` | Historical $X$ initialization in the operator basis |
| `seed.py`, `solver.py` | Near-diagonal seed and weighted local GMRES |
| `series.py`, `zsolve.py`, `restart.py` | Continuation, diagnostics and atomic pass checkpoints |
| `suffix.py` | Blockwise right environments for forward and endpoint passes |
| `mirror.py` | Reflection projection and recompression |
