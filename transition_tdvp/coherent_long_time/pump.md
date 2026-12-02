# Fermion pump on an open chain

The positive canonical root can be advanced at any finite time in $O(N)$ work and storage for the uniform creation pump. A physical-site tensor representation has a separate cost that depends on time and bond dimension. At $t=8$, bond 256 put the tested Schmidt construction below $10^{-4}$ on both 64 and 128 sites. At $t=N^2$, the positive two-hole-orbital construction met the same target on 4,096 sites at bond 20. These are different physical time regimes. The main-text model develops algebraic conditional correlations at arbitrarily short positive time in the thermodynamic limit. [Negari, Zou and Hsieh](https://arxiv.org/abs/2610.18983)

## Canonical-root evolution and branch choice

Use $N$ sites, vacuum initial state, open-end creation jumps $c_j^\dagger+c_{j+1}^\dagger$ at unit rate, and the standard Lindblad dissipator. The jump Gram matrix has eigenvectors and rates

$$
 U_{jk}=(-1)^j\sqrt{(2-\delta_{k0})/N}\cos[\pi(j+1/2)k/N],
 \qquad \lambda_k=4\sin^2(\pi k/2N),\qquad j,k=0,\ldots,N-1 .
$$

A fixed number-preserving Fock rotation relates the physical sites to these orbitals. In that basis, the entire state is $X=\bigotimes_k\mathrm{diag}(a_k,b_k)$, where each pair comprises the two nonnegative, individually normalized root amplitudes. A checkpoint stores two binary arrays. Its exact interpretation divides each pair by its exact Euclidean norm. Given the *incoming* checkpoint and $h=\lambda_k\Delta t$, the update is

$$
 a'_k=e^{-h/2}a_k,\qquad b'_k=\mathrm{hypot}(b_k,\,a_k\sqrt{-\mathrm{expm1}(-h)}).
$$

Squaring this pair yields the single-orbital gain channel. The positive square root resolves every newly occupied branch, including the initial $O(\sqrt{\Delta t})$ amplitudes. The signed Frobenius distance throughout this report is $\|X_{\mathrm{stored}}-\sqrt{\rho_{\mathrm{exact}}}\|_F$, with no phase optimization. The binary update consumes only $X$. The exact empty $k=0$ branch persists for the original jumps. A switch that adds a commuting jump pumping $k=0$ at rate 0.8 after $t=8$ opens that branch. At $N=8$, $\Delta t=1/16$, the occupied weight was 0.0487706. The physical signed error was $2.71\,10^{-15}$; reversing the new branch sign gave 0.44168 even though the squared roots differed by only $1.98\,10^{-16}$. Positivity follows mode by mode, so a separately fitted witness is unnecessary here. General interacting generators or changes that rotate the gain orbitals require another solver. [Implementation](pump.py) · [Switch control](results/pump/switch.jsonl)

The independent scalar audit encloses the exact channel applied to each incoming normalized binary pair using 50-digit directed intervals. Rational alternating series bracket $\pi$ and the sines of the exact lattice angles. Decimal exponentials and square roots are rounded outward. For normalized nonnegative pairs $v_k,w_k$, their product states obey $\|\otimes v_k-\otimes w_k\|^2 \le \sum_k\|v_k-w_k\|^2$. The classical gain channel contracts this Hellinger distance. The sum of the measured one-step upper bounds therefore covers the full numerical path from vacuum to each sampled checkpoint. [Directed implementation](pump_enclosure.py) · [Python decimal arithmetic](https://docs.python.org/3/library/decimal.html)

| Sites | Last time $4N^2$ | Stored root bytes per time | Signed modal path upper | Distance to stationary root at $N^2$ |
|---:|---:|---:|---:|---:|
| 128 | 65,536 | 2,048 | $2.15\,10^{-15}$ | 0.0071937 |
| 1,024 | 4,194,304 | 16,384 | $6.59\,10^{-15}$ | 0.0071920 |
| 4,096 | 67,108,864 | 65,536 | $1.29\,10^{-14}$ | 0.0071919 |
| 65,536 | 17,179,869,184 | 1,048,576 | numerical replay only | 0.0071919 |

The slowest bright rate scales as $\pi^2/N^2$. At $t=8$ the 4,096-site root is distance $\sqrt{2}$ from its stationary limit to binary precision. At $4N^2$ that distance is $2.68\,10^{-9}$. The runs retain all 120 numerical steps, including 110 interval-audited steps through 4,096 sites. The largest run tests storage and arithmetic throughput. [Step data](results/pump/modal.jsonl)

## Physical-site MPO at a fixed time

Vectorize $X$ with local output and input bits $(p,j)$. In the interleaved doubled particle/hole basis the vector is a Slater determinant. Its occupied columns are the interleaved rows of $U\,\mathrm{diag}(b)\,U^T$ and $U\,\mathrm{diag}(a)\,U^T$. Right multiplication by $U^T$ fixes its orientation. Diagonalize the physical prefix correlation block at every cut. Compute both the occupied and empty probabilities as squared norms of projections against the occupied orbitals and their complement. Keep the $\chi$ most probable many-body products using sequential binary pruning. Finally connect the adjacent prefix Slater bases by determinant overlaps. In zero-based site order the local factor $(-1)^{pi+j(r+p+j)}$ converts the doubled basis to the repository's paired-site convention, where $i$ is the site and $r$ the doubled particle count of the previous prefix. The stored physical core axis is $2p+j$.

For left Schmidt projectors $P_i$ with discarded probabilities $s_i$, the stored ideal vector is $P_1P_2\cdots P_{N-1}|X\rangle$. Orthogonality of $(1-P_i)|X\rangle$ and $P_i(|X\rangle-v)$ gives the upper $(\sum_i s_i)^{1/2}$. Every bond-$\chi$ approximation has error at least $\max_i \sqrt{s_i}$ for the optimal cut spaces. We compute this necessary floor separately from the cross-cut projector block. Each singular value $\sigma$ gives the smaller occupation probability $2\sigma^2/(1+\sqrt{1-4\sigma^2})$. This avoids loss of precision when occupied-sector eigenvectors are nearly degenerate. At eight sites, $t=128$, bond 32, the naive product of diagonal occupancies gave a false floor of $1.49\times10^{-11}$ despite a dense Schmidt tail near $10^{-16}$. The records retain that diagnostic under `projection_cut_estimate` and report the cross-block result as `cut_lower`. The verifier compares every small-chain floor with the full spatial Schmidt SVD. The following entries are the upper for the explicit signed physical root at $t=8$, computed in binary64. The eigensystems and determinants do not have directed rounding certificates. The implicit state retains positivity; projection onto finite Schmidt spaces can break exact Hermiticity or positivity. The signed distance bounds these defects in exact arithmetic. [Physical-site implementation](pump_schmidt.py) · [Cut-by-cut errors and cost](results/pump/schmidt.jsonl)

| Sites | Bond 32 | Bond 64 | Bond 128 | Bond 256 |
|---:|---:|---:|---:|---:|
| 8 | $6.71\,10^{-5}$ | $2.25\,10^{-7}$ | $4.63\,10^{-10}$ | — |
| 16 | $2.53\,10^{-3}$ | $1.48\,10^{-4}$ | $5.72\,10^{-6}$ | — |
| 32 | $7.62\,10^{-3}$ | $9.73\,10^{-4}$ | $8.40\,10^{-5}$ | — |
| 64 | — | $2.79\,10^{-3}$ | $3.22\,10^{-4}$ | $3.10\,10^{-5}$ |
| 128 | — | $5.47\,10^{-3}$ | $7.23\,10^{-4}$ | $8.78\,10^{-5}$ |

At $N=128,t=8,\chi=64$, the single-cut lower floor $6.40\,10^{-4}$ already exceeds the $10^{-4}$ target. At $\chi=128$ the floor is $8.88\,10^{-5}$; the interval between lower and upper leaves the target undecided. At $N=32,\chi=128$ the worst measured upper across $t=0.125,0.5,2,8,32,128$ was $8.40\,10^{-5}$. The 128-site grid covers $t=8,128$. The extended $t=8,\chi=256$ construction took 32.65 seconds and materialized 258,517,120 bytes of spatial cores. At $t=128$ the same size and bond gave an upper of $2.64\times10^{-5}$. Exports are snapshots regenerated from the evolving modal root. There is no continuity guarantee between sampled spatial exports. [Spatial records](results/pump/schmidt.jsonl) · [Extended 128-site controls](results/pump/extended.jsonl)

The independent physical single-particle matrix exponential, evaluated through $N=64$, matched the local covariance to $7.60\,10^{-15}$ per entry. Thirty small-chain spatial results include direct signed norms against dense Fock-space roots. At $N=8,t=8,\chi=32$ the actual error was $6.68\,10^{-5}$ against an upper of $6.71\,10^{-5}$. A direct sparse Jordan–Wigner Lindblad exponential tests the finite-time channel independently at four sites. A local Givens-gate export at $N=32,t=8,\chi=64$ gave a truncation upper of 0.0427 across 683 gates. The direct Schmidt projection gives $9.73\,10^{-4}$ at the same bond and time. [Controls](results/pump/controls.jsonl) · [Gate comparison](results/pump/gate_comparison.jsonl) · [Fishman and White](https://arxiv.org/abs/1504.07701)

### A Hermitian normalized spatial root

For a truncated Schmidt MPO $A$ with signed error $e<1$, project to $H=(A+A^\dagger)/2$ and set $Y=H/\|H\|_F$. The Hermitian projection is orthogonal in the real Hilbert–Schmidt inner product, so $\|H-X\|_F\le e$ for the unit principal root $X$. The distance from $X$ to the ray through $H$ is $\sin\theta\le e$, and $e<1$ forces an acute angle. Consequently
$$
\|Y-X\|_F\le e\sqrt{\frac{2}{1+\sqrt{1-e^2}}}.
$$
The direct sum keeps all tensor blocks, at most doubles the bond, and uses the same real coefficient on conjugate blocks. The represented Hermitian $Y$ supplies the positive density $Y^2$. Normalization and the signed bound are evaluated in binary64. A positive witness or another sign check is still needed to certify positivity of $Y$ itself.

At eight sites, $t=8$, raw bond 32, the normalized output had actual signed error $5.42\times10^{-5}$, negative-part norm $2.72\times10^{-5}$, Hermiticity defect $1.51\times10^{-16}$ in the dense contraction, and $\operatorname{Tr}Y^2=1$ at displayed precision. At 32 sites, $t=8$, conversion from bond 128 to 256 took 0.046 s, allocated 115,630,336 bytes of output cores, and gave a signed upper estimate $8.402\times10^{-5}$ including modal path error. An independent right-to-left QR gave $\|Y\|_F=0.9999999999999998$. The receipts bind the original physical archive by hash and store the exact binary weight needed to reconstruct all blocks. [Implementation and loader](pump_normalized.py) · [Eight-site receipt](results/pump_normalized/n8_T8.json) · [32-site receipt](results/pump_normalized/n32_T8.json)

## Positive late-time physical-site MPO

Start from the filled projector in the physical-site basis. For every retained hole orbital $d_k=\sum_j U_{jk}c_j$, apply $Y\mapsto b_k Y+a_k d_kYd_k^\dagger$. These are positive maps. Each new orbital is initially filled in every incoming configuration. Induction gives the signed positive canonical root for that set of independent holes. Replacing the remaining nearly filled modes by their filled projector incurs squared error $2(1-\prod_{\mathrm{dropped}}b_k)$. Choose discarded orbitals in ascending $a_k$ order. The Jordan–Wigner MPO for $d_k$ has bond 2. Each retained positive map costs a factor of 5 in the uncompressed construction, or 4 for a strictly empty dark orbital. The check uses the signed root itself, including the probability-amplitude tails. [MPO construction](pump_holes.py)

| Sites | Time | Stored physical bond | Signed physical upper, including path and roundoff |
|---:|---:|---:|---:|
| 128 | $N^2/4$ | 100 | $1.52\,10^{-5}$ |
| 1,024 | $N^2$ | 20 | $2.68\,10^{-9}$ |
| 4,096 | $N^2$ | 20 | $2.68\,10^{-9}$ |
| 4,096 | $4N^2$ | 4 | $2.68\,10^{-9}$ |

The 4,096-site, bond-20 MPO contained 52.4 MB of binary64 physical cores. The raw construction returned a resource limit in 18 of 45 attempts under a bond cap of 128 and a 128 MB estimate. At $N=1,024,t=N^2/4$, an intermediate bond of 100 already broke the memory budget. At $N=32,t=8$, the raw construction reached bond 500. These stops depend on this chosen representation. The direct Schmidt exporter handles the latter case. [Physical build receipts and stopped cases](results/pump/holes.jsonl)

**Roundoff in the late MPO.** For every retained orbital, direct angle enclosures give $\|\widehat u-u\|_2\le e$. The canonical anticommutation relations give the same operator-norm bound for $d(\widehat u)-d(u)$. The ideal incoming branch has unit Frobenius norm. On propagation, a prior error grows by at most $\widehat b+\widehat a(1+e)^2$, with an additional $|\widehat b-b|+|\widehat a-a|(1+e)^2+ae(2+e)$. A fixed virtual path in the raw JW MPO has at most $M=3N\,n_\mathrm{kept}$ multiplications, with at most one nonzero physical product for each fixed pair of JW paths. The construction verifies the factors stay above the binary normal underflow boundary locally. Standard nearest-rounded binary64 products then give relative error at most $M2^{-53}/(1-M2^{-53})$ on a path. After dropping signs, an absolute annihilation operator maps $j$-hole configurations to $j+1$ holes with norm at most $\sqrt{j+1}\,\|\widehat u\|_2$, by Cauchy–Schwarz on the at most $j+1$ possible precursor sites. Thus the Frobenius envelope for the absolute sum of paths is bounded by $\prod_{j=0}^{n_\mathrm{kept}-1}[\widehat b_j+(j+1)\widehat a_j(1+e_j)^2]$. The bound includes mode rounding, stored-core construction, mask, and the evolving modal path. Hashes identify the binary arrays covered. Subsequent floating-point contractions of an observable can add their own rounding error. [Certificate implementation](pump_enclosure.py)

## Conditional correlations

The finite open-chain runs score centered, single-site endpoints separated by a buffer, using Gaussian entropies derived from $X^2$. At $N=1,024,t=8$, CMI was 0.04307 nats for one buffer site and 0.00014195 for 16. At $t=N^2$ the same numbers were 0.00051194 and 0.00005845. These finite-window data do not extract a thermodynamic Markov length. They show that the positive modal trajectory can pass the critical pump regime while the bond needed for a given global spatial accuracy grows with size. [All 185 CMI measurements](results/pump/cmi.jsonl)

## Reproduction and checkpoints

Run from the repository root with NumPy, SciPy and pytest available. Independently of an eigensolver's basis choice in degenerate spaces, compare physical signed distances when checking different BLAS implementations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.coherent_long_time.pump_runs modal holes schmidt extended controls switch gate cmi
python3 -m transition_tdvp.coherent_long_time.pump_audit
python3 -m transition_tdvp.coherent_long_time.pump_normalized
python3 -m pytest -q transition_tdvp/coherent_long_time/test_pump.py
```

The modal archives hold times, empty amplitudes, and occupied amplitudes. Physical archives contain tensors named `x0`, `x1`, … with axes (left bond, paired physical index, right bond). Load them with `pump_audit.load_mpo`. Norms require canonicalization before inspecting individual tensors. The verifier replays every modal step and interval result, checks the small-case signed errors, compares the saved 32-site physical MPO against regeneration and checks the late 1,024-site physical archive against its construction receipt.

- [8-site physical root at $t=8$](results/pump/n8_T8_physical.npz) · [32-site physical root at $t=8$](results/pump/n32_T8_physical.npz) · [1,024-site physical root at $t=1,048,576$](results/pump/n1024_T1048576_physical.npz)
- [Largest modal trajectory](results/pump/n65536_modal.npz) · [Verification and SHA-256 hashes](results/pump/verification.json) · [Regression tests](results/pump/tests.txt)
