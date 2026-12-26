# What survives dephasing in the critical Ising chain?

The clean state has two independent copies in its canonical purification. Complete dephasing in either of the two bases studied here leaves a single, locally encoded Ising wave function. Between these endpoints we can ask whether the two order fields remain independent, become correlated, or coincide at long distances.

The distinction matters for interpreting the numerics. For every fixed nonzero **X** noise strength we can prove that the smeared order fields coincide in the scaling limit. The identification of the full infrared theory with a single Ising CFT uses additional numerical evidence. For **Z** noise we have exact identities and finite-size bounds, together with numerical evidence for two Ising sectors at weak noise. The limiting theory for all intermediate noise strengths remains open.

## 1. Conventions and exact endpoints

On an open chain of $N$ sites numbered from zero take the even ground state $|0\rangle$ of

$$
H=-\sum_{j=0}^{N-2}X_jX_{j+1}-\sum_{j=0}^{N-1}Z_j .
$$

Write $\omega=|0\rangle\langle0|$, $\rho=\mathcal N(\omega)$, and $\mathcal N=\bigotimes_i\mathcal N_i$ with
$\mathcal N_i(\sigma)=(1-p)\sigma+p P_i\sigma P_i$, $P=X$ or $Z$, $0\le p\le1/2$. Put $t=1-2p$. With $Y=\sqrt{\rho}$ the **principal** root, the canonical purification (CP) has amplitudes $Y_{xy}$ in the doubled computational basis. Its norm is one. In this convention

$$
\langle A\otimes B^*\rangle_{\rm CP}
=\operatorname{Tr}(Y A Y B^\dagger).
$$

A spatial cut groups the two spins at each site together. Cutting between copies would measure the mixed-state entropy instead. For a conformal ground state on an open interval, $S(N/2)=(c/6)\log N+\mathrm{const}+\cdots$. We use natural logarithms for entropy and quote finite-size estimators

$$
c_{\rm eff}=\frac{6[S(N/2;N)-S(N/4;N/2)]}{\log 2},
\qquad
\eta_{\rm eff}=-\log_2\frac{G(N,r)}{G(N/2,r/2)}.
$$

The separation fraction $r/N$ is fixed, usually $1/8$. The central pair has $i=\lfloor(N-r)/2\rfloor$, $j=i+r$. A scaling dimension $\Delta$ gives the bulk two-point power $\eta=2\Delta$.

* At $p=0$, $Y=\omega$ and the state is $|0\rangle\otimes|0^*\rangle$. Thus $c=1$.
* At $p=1/2$, the channel deletes off-diagonal entries in the measured basis. The clean amplitudes $a_x$ can be chosen nonnegative there. In the $X$ basis the single flips from $-Z_i$ connect all configurations. In the $Z$ basis the pair flips from $-X_iX_{i+1}$ connect the even sector. The Perron–Frobenius theorem on the relevant sector gives the sign choice. The CP is $\sum_x a_x|x,x^*\rangle$, a product of on-site isometries applied to the clean state. Its spatial Schmidt values equal those of a single chain, so $c=1/2$.

Below $T_i=X_i\otimes I$, $\bar T_i=I\otimes X_i$, $Q_A(i)=A_i\otimes A_i^*$, and $C_0=\langle X_iX_j\rangle_0$. Subscript 0 denotes the clean state.

## 2. X noise locks the smeared order fields

**Exact argument.** All functions of the $X_i$ on either copy have their clean distribution. For a real linear combination $F=\sum_i f_i X_i$, the difference between copies obeys

$$
\langle(F\otimes I-I\otimes F)^2\rangle_{\rm CP}
=2 I_\rho(F),\qquad
I_\rho(F)=\operatorname{Tr}(\rho F^2)-\operatorname{Tr}(YFYF)
=\tfrac12\|[Y,F]\|_2^2 ,
$$

where the norm is Hilbert–Schmidt. Resolve each channel with
$K_s=(\sqrt{1-p}\,I+s\sqrt p\,X)/\sqrt2$, $s=\pm1$. Conditional on a clean configuration $x_i=\pm1$ the outcomes are independent and have mean $m x_i$ with $m=2\sqrt{p(1-p)}$. The post-measurement pure states have the conditional $X$ distributions by Born's rule.

[Convexity of skew information](https://arxiv.org/abs/0903.2895) bounds $I_\rho(F)$ by the ensemble average of the pure-state variances. This is the minimum mean-square error in estimating $F(x)$ from the outcomes. The explicit estimator $\widehat F=\sum_i f_i s_i/m$ is conditionally unbiased, with variance $\kappa\sum_i f_i^2$, $\kappa=m^{-2}-1$. Consequently

$$
\langle(F\otimes I-I\otimes F)^2\rangle_{\rm CP}
\le 2\kappa\sum_i f_i^2.
$$

The spin dimension $1/8$ fixes the field normalization $f_i=R^{-7/8} f(i/R)$ for bounded, compactly supported $f$. The bound is $O_p(R^{-3/4})$ for fixed $p>0$. The two smeared fields converge to the same realization of the clean scaling field whenever the clean limit exists. The estimate is nonuniform as $p\downarrow0$ and leaves room for other gapless fields invisible to the order parameter.

### A four-spin consequence

Let $M_a$ be averages over four disjoint blocks of width $w$ separated by distances of order $R$. Split the blocks between the two copies into nonempty sets $A,B$ and write $F=\prod_{a\in A} M_a$, $H=\prod_{b\in B} M_b$. Multiplying the unbiased block estimators gives

$$
I_\rho(F)\le
\mathbb E\left[\prod_{a\in A}(M_a^2+\kappa/w)-\prod_{a\in A}M_a^2\right]
\le (1+\kappa/w)^{|A|}-1 .
$$

Cauchy–Schwarz for the polarized commutator form bounds
$|\langle FH\rangle_0-\operatorname{Tr}(YFYH)|$ by $\sqrt{I_\rho(F)I_\rho(H)}$. With $w=\lfloor R^\alpha\rfloor$ and $1/2<\alpha<1$, the error is $o(R^{-1/2})$, smaller than the clean four-spin signal. In the infinite bulk the clean four-point function divided by the adjacent pair correlators is $(1-z)^{-1/4}$ at leading order, where $z=x_{12}x_{34}/(x_{13}x_{24})$ for ordered points with distances $x_{ij}$. The finite open-chain tests use clean lattice determinants directly. The proof applies to block averages. A pointwise test probes additional lattice corrections.

### Diagnostics beyond the spin sector

For $X$ dephasing use $P_i'=Q_Z(i)$, $D_{ij}=\prod_{i\le k<j}P_k'$ and $V_i=Y_i^{\rm Pauli}\otimes Z_i$. The matrices $P_i',T_i,V_i$ anticommute pairwise on site $i$. Hence $\gamma_i=D_{0i}(T_i+V_i)/\sqrt2$ are Majoranas. At complete $X$ dephasing these operators act on the encoded Ising spins. For partial dephasing they give independent tests.

* The expected clean powers of $\langle D_{ij}\rangle$ and $F_{ij}=\langle-i\gamma_i\gamma_j\rangle$ are $1/4$ and $1$. At $p=1/4$ the slopes over $64\to256$ sites (two doublings) are $0.25131$ and $1.00283$ at $r=N/8$. A Gaussian four-point benchmark for the two bilinears divided by $F_{ij}F_{kl}$ is $1+(F_{il}F_{jk}-F_{ik}F_{jl})/(F_{ij}F_{kl})$.
* At $k=i+d$ insert an energy candidate $O$, for example $Q_Z$, and subtract its one-point function. For $r=j-i$ use

$$
R_O=\frac{d(r-d)}{r^2}
\frac{\langle T_i\bar T_j(O_k-\langle O_k\rangle)\rangle}
{\langle T_i\bar T_j\rangle\sqrt{\langle O_iO_j\rangle_c}} .
$$

The subscript $c$ subtracts the product of the means. The line three-point function for dimensions $(1/8,1/8,1)$ divided by the spin two-point function is proportional to $r/[d(r-d)]$. The remaining energy normalization and distance factor cancel in $R_O$. With unit two-point normalization, the [Ising OPE](https://arxiv.org/abs/1901.06439) gives $|C_{\sigma\sigma\epsilon}|=1/2$ up to the choice of energy sign. At $N=256$, midpoint $d=r/2$, separations $8,16,32$ and offsets $-4$ through $3$, the averaged $R_{Q_Z}$ are $-0.4929,-0.5324,-0.5997$. The clean finite-chain $XXZ$ values are $-0.4901,-0.5325,-0.5976$. This comparison resolves substantial boundary and lattice drift. Agreement in these channels and $c_{\rm eff}\simeq0.5001$ support the single-Ising interpretation. No test here proves Gaussianity or excludes all additional modes.

## 3. Z noise preserves two parities

The state $\rho$ is supported on even $\prod_i Z_i$ parity, so both indices of $Y$ are even. The CP is invariant under flipping either copy's order field separately. In particular $\langle Q_X(i)\rangle=\langle T_i\bar T_j\rangle=0$. With $U=X_iX_j$,

$$
G_X=\langle Q_X(i)Q_X(j)\rangle
=\operatorname{Tr}(Y U Y U),\qquad
T=G_X/C_0 .
$$

The symbol $T$ without an index denotes a ratio. Under the adjoint channel each single-copy Pauli string is multiplied by $t^k$ where $k$ counts sites carrying $X$ or $Y^{\rm Pauli}$. Thus $\langle T_iT_j\rangle=t^2 C_0$, all $Z$ strings are unchanged, and every single-copy Jordan–Wigner bilinear with distinct endpoints is multiplied by $t^2$. For instance the Majoranas $(\prod_{k<i}Z_k)X_i$ and $(\prod_{k<i}Z_k)Y_i^{\rm Pauli}$ have only two transverse endpoints in their bilinears. The nonzero leading $1/r$ Majorana correlator for $t>0$ retains the clean exponent. These are exact single-copy checks. They leave the correlations **between** copies undetermined.

### Testing a product of two Ising theories

If the leading fields of the two copies are independent Ising spins, $Q_X$ has dimension $1/4$ and $G_X$ has power $1/2$. At complete dephasing $Q_X$ flips the encoded spin and the power is $1/4$. A complementary test at $i<j<k<l$ is

$$
R_{ABAB}=\frac{\langle T_i\bar T_j T_k\bar T_l\rangle}
{\langle T_i T_k\rangle\langle\bar T_j\bar T_l\rangle}.
$$

The product prediction is one. For $Z$ noise this pairs the two insertions from each copy. Under $X$ noise one can instead use the **adjacent**, mixed-copy denominators in the four-spin test of section 2. Those denominators vanish identically under $Z$ noise.

For $p=0.25$, equal spacings $N/8$ and working cap 56, the $Z$ ratio falls from $1.274$ to $1.231$ to $1.163$ at $N=64,128,256$. The last deviation is still appreciable. At this noise strength the central $128\to256$ slopes of $G_X$ are $0.5023$ (cap 48) and $0.4967$ (cap 56), while $c_{\rm eff}$ is about $1.06$. These finite-size tests favor the two-copy interpretation. Central charge alone cannot distinguish two independent Ising theories from other $c=1$ theories.

### Affinity and a different doubled state

$G_X$ is the affinity $\operatorname{Tr}(\sqrt\rho\sqrt{U\rho U})$. Increasing $p$ amounts to composing with more random $Z$ flips, which commute with conjugation by $U$ as channels. Joint concavity of the affinity and unitary invariance imply monotonic increase. The two exact endpoints then give

$$
C_0^2\le G_X\le C_0 .
$$

Vectorizing $\rho$ and normalizing by $\sqrt{\operatorname{Tr}\rho^2}$ gives $R_2=\operatorname{Tr}(\rho U\rho U)/\operatorname{Tr}(\rho^2)$. In the $Z$ basis $\rho_{xy}=a_x a_y t^{|x\oplus y|}$. Flipping both strings at the two probe sites preserves their mismatch set. Thus the four-amplitude contraction for $R_2$ has local weights $1,t^2$ for equal and unequal bits. The comparison with $R_1=G_X$ isolates the dependence on the choice of doubled state.

## 4. Why strong Z noise can look like a single copy

Work on even $Z$ strings, identify a flip set with its bit string, and write $u=\{i,j\}$, $C_v=\langle\prod_{k\in v}X_k\rangle_0$, so $C_u=C_0$ in the pair notation. Set

$$
D=\operatorname{diag}(a_x),\qquad
K_{xy}=t^{|x\oplus y|},\qquad
\rho=DKD,\qquad
f_x(v)=Y_{x,x\oplus v}/a_x,\qquad
\mu(x)=a_x a_{x\oplus u}/C_u .
$$

Each $f_x$ is a unit vector because $(Y^2)_{xx}=a_x^2$. Contracting the two roots in relative-flip coordinates gives the exact identity

$$
1-T=\tfrac12\mathbb E_\mu\|f_x-f_{x\oplus u}\|^2.
$$

### A finite-chain bound independent of SIIP

For $0<p\le1/2$ put $b=(1-t^2)^{N/4}$. Fourier characters of weight $k$ on the even subgroup diagonalize $K$. Summing $t^{|v|}$ against a character over even $v$ gives the average of $(1+t)^{N-k}(1-t)^k$ and the expression with $k\leftrightarrow N-k$. Thus the eigenvalue is $b^2\cosh[(N-2k)\operatorname{arctanh}t]$ and $\rho\succeq b^2D^2$.

The triangle inequality through the empty-flip vector, followed by squaring and averaging, gives $1-T\le4\mathbb E_\mu(1-Y_{xx}/a_x)$. Put $E=\rho-D^2$. Use $\sqrt A=\pi^{-1}\int_0^\infty s^{-1/2}A(A+sI)^{-1}ds$ and apply the resolvent identity twice. The linear diagonal term vanishes because $E_{xx}=0$. This yields

$$
a_x-Y_{xx}
=\frac1\pi\int_0^\infty
\frac{\sqrt{s}\,[E(\rho+sI)^{-1}E]_{xx}}{(a_x^2+s)^2}\,ds
\le\sum_{y\ne x}t^{2|x\oplus y|}
\frac{a_x a_y^2}{2(a_x+b a_y)^2}
\le\frac{1}{8b}\sum_{y\ne x}t^{2|x\oplus y|}a_y .
$$

Here we bounded the inverse by $(b^2D^2+sI)^{-1}$. Averaging gives

$$
0\le 1-T\le \frac{1}{2 b C_u}
\sum_{v\ne\emptyset,\ |v|\ {\rm even}} t^{2|v|} C_{u\oplus v}.
$$

For efficient evaluation put $A_2=\sum_{|v|=2}C_{u\oplus v}$, $S=\sum_{k<l}C_{kl}$, $B=(\sum_k C_{ik})(\sum_l C_{jl})$, $C_{kk}=1$, $q=t^4S$. The sum above is bounded by

$$
t^4 A_2+\min\left\{
\sum_{m\ge2}\binom{N}{2m}t^{4m},
\ C_u(e^q-1-q)+t^4 B(e^q-1)
\right\}.
$$

The first tail uses $C_v\le1$. For the second, Trotterize in the $X$ basis to a ferromagnetic classical Ising model. The [random-current switching lemma](https://arxiv.org/abs/1912.07973) bounds an even spin moment by the sum over pairings of two-point functions. Indeed a chosen source must connect to another source. Summing over partners and switching the pair of sources gives the recursive bound. Coincident insertions can pair with themselves. For $2m$ extra sites, pairing $i,j$ together costs at most $C_u S^m/m!$. Pairing them separately costs at most $B S^{m-1}/(m-1)!$. For the clean finite chain compute the correlations by taking the polar factor $g$ of the lower bidiagonal matrix with diagonal $1$ and subdiagonal $-1$. For ordered endpoints use the union $J$ of alternating half-open intervals between successive endpoints. Wick's rule gives $C_v=\det(-g_{J+1,J})$.

An independent lower bound uses $h=(K^{-1})_{xx}$, the binomial average of the inverse eigenvalues above with weights $2^{-N}\binom Nk$. Put $L=D^{-1/2}YD^{-1/2}$, $L'=ULU$ and $W=(DUDU)^{1/2}$. For spectral projectors $P_a,Q_d$ of $L,L'$ the nonnegative numbers $\operatorname{Tr}(WP_aWQ_d)/C_u$ sum to one and give $\mathbb E(ad)=T$. Since $(L^{-1})_{xx}=a_x(\rho^{-1/2})_{xx}\le a_x\sqrt{(\rho^{-1})_{xx}}=\sqrt h$, the expectations of $1/a,1/d$ are at most $\sqrt h$. Applying Hölder to $(ad)^{1/3}a^{-1/3}d^{-1/3}$ gives $T\ge1/h$.

At $p=0.48$ and $r=N/8$, the combined lower bound on $T$ is approximately $0.996627$ at $N=128$ and $0.987727$ at $N=256$. Using $T\le1$ at each size constrains the exact doubling slope to $(0.2453,0.2681)$. These numbers are floating-point evaluations of analytic inequalities. Even an exact solver would be unable to see a slope near $1/2$ at these sizes and this $p$.

### Expansion and its limits

At fixed finite $N$, $D$ is positive on the even sector and $Y=D+t^2 A+t^4 B_4+\cdots$ is analytic near $t=0$. Matching coefficients in $Y^2=\rho$ gives $DA+AD=\rho^{(2)}$ and $DB_4+B_4D=\rho^{(4)}-A^2$, where superscripts denote coefficients in $t$. The matrix $A$ has support only on pairs at Hamming distance two. For $|v|=2$, $y=x\oplus v$ define

$$
h_v(x)=\frac{A_{xy}}{a_x}=\frac{a_y}{a_x+a_y},
\qquad b_v(x)=\frac{(B_4)_{xy}}{a_x}=-\frac{(A^2)_{xy}}{a_x(a_x+a_y)}.
$$

All rows start at the same empty-flip vector. With $\delta_u h_v=h_v(x)-h_v(x\oplus u)$ the squared-distance identity therefore gives

$$
1-T=t^4 K_4+t^6 K_6+O_N(t^8),\qquad
K_4=\tfrac12\mathbb E_\mu\sum_{|v|=2}(\delta_u h_v)^2,
\qquad K_6=\mathbb E_\mu\sum_{|v|=2}\delta_u h_v\,\delta_u b_v.
$$

The [expansion calculation](../expansion/theory.md) derives the coefficients and gives the sampling algorithm. The observed growth of these coefficients is compatible with $K_4\sim N^{7/4}$ and $|K_6|\sim N^{21/8}$, suggesting $x=t^2N^{7/8}$. Setting $x=1$ gives $N_\times=t^{-16/7}$, about 1568 at $p=0.48$. This estimates when the first two terms can become comparable. There is no uniform remainder estimate here. A scaling function and the fixed-$p$ thermodynamic limit cannot be deduced from these two coefficients.

In the [fixed-$x$ data](../reference/matched.csv), the $x=0.2048$ sequence has $1-T$ between $3.9\times 10^{-4}$ and $4.3\times 10^{-4}$ over $N=32,64,128,256$. At $x=1.28$ the deficit ranges from $0.0085$ to $0.0099$ over $N=64,128,256$. The schedule changes $p$ with $N$ for this comparison. The apparent collapse is suggestive and sensitive to input truncation. The fixed-$p$ slopes are a separate test.

## 5. How this relates to error correction and phase equivalence

The [Ising CFT code study](https://arxiv.org/abs/2406.09555) probes recovery of low-energy quantum information. Its dephasing parameter equals $2p$ here. The data for unflagged $Z$ noise suggest a threshold at complete dephasing, with limited system sizes in that study. Its $X$ threshold is zero. The [local lifting theorem](https://arxiv.org/abs/2610.41926) concerns a different hypothesis. A finite-layer locally reversible channel circuit lifts to an approximate finite-depth local unitary circuit on canonical purifications. General code recovery allows a nonlocal decoder.

In fact, for exact correction on a code with projector $P$, rotate the Kraus operators so that $P E_a^\dagger E_b P=\lambda_a\delta_{ab}P$. The map $V(|\psi\rangle\otimes|a\rangle)=E_a|\psi\rangle/\sqrt{\lambda_a}$ is isometric on the code times the nonzero syndrome support. Writing $\tau=\operatorname{diag}(\lambda_a)$, we get $\mathcal N(\sigma)=V(\sigma\otimes\tau)V^\dagger$ for code states. Taking the square root and vectorizing gives $V\otimes\bar V$ acting on the product of the two canonical purifications, after regrouping indices. This factorization gives no spatial locality bound on $V$.

### A conditional link for smeared spins under Z noise

The following sufficient condition makes the extra input explicit. Fix $t>0$, let $F=\sum_i f_i X_i$ with real coefficients, $A=e^{iF}$ and $\widetilde A=e^{iF/t}$. Let $W$ be the Stinespring isometry recording the independent random $Z$ flips in an environment, and let $\mathcal N^c$ be its complementary channel. Then

$$
\| (\widetilde A\otimes I)W-W A\|_\infty
\le \delta_f,\qquad
\delta_f^2=\frac{1-t^2}{t^2}\sum_i f_i^2 .
$$

To see this, condition on the error string $s$. After commuting its flips through $\widetilde A$, the phase mismatch is $\sum_i f_i[(-1)^{s_i}/t-1]X_i$. Use $|e^{ix}-1|\le |x|$ and average the squared mismatch. Independence and zero mean remove every cross term.

For any operator $B$ of norm at most one on the second copy,

$$
\left|\langle\widetilde A\otimes B\rangle_{{\rm CP},c}\right|
\le 2\delta_f+
\left\|\mathcal N^c\big[(A-\langle A\rangle_0 I)\omega\big]\right\|_1 .
$$

Indeed, the canonical purification and $W|0\rangle$ purify the same output. Their Schmidt bases identify $B$ on the occupied ancilla support with an environment contraction of norm at most one. Substitute $WA|0\rangle$ for $(\widetilde A\otimes I)W|0\rangle$ in both the joint and disconnected terms, at cost at most $2\delta_f$. Tracing over the physical system and using trace-norm duality gives the last term.

For the normalized smearing in section 2, $\delta_f=O_p(R^{-3/8})$. If the environment decouples asymptotically on the span of $|0\rangle$ and $A|0\rangle$ for every such smearing, the last term tends to zero. Applying this to characteristic functions of both copies would give independent clean smeared order fields after rescaling by $1/t$. Recovery on a specified finite CFT code does **not** by itself give this hypothesis for the entire family of smeared excitations. Establishing it and controlling other operator sectors remain separate questions. The numerical correspondence tested here is a conjecture about infrared physics, with no claim of a constructed locally reversible circuit.
