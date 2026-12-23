# Local lift and independent signed grading

[Results](REPORT.md) · [Loss measurement](physical/README.md) · [Ranked solver](ranked/README.md) · [Independent density bound](ranked/CERTIFICATE.md) · [Reproduction](REPLAY.md)

## What the lift does

Vectorize the signed amplitude $Y$ with a physical and a copy index per site, pairing those indices in site order. The goal is the **principal** root $R=\sqrt{\rho}$. A unitary conjugation of the density lifts exactly to $U\otimes\bar U$ on these pairs. A dissipative map generally has no exact lift on a chosen window. For known initial and final roots, unfold both with that window on the rows. Their best single-unitary distance satisfies

$$
d_*^2=\|X\|_F^2+\|Z\|_F^2-2\|ZX^\dagger\|_* .
$$

A thin QR of the combined column span permits a stable direct residual evaluation. Only the diagnostic receives these roots. The controller must **predict** the target, fit a paired unitary, apply it to the live amplitude and then pay any compression cost. These are distinct errors. With exact incoming and outgoing roots $R_i,R_{i+1}$, actual unitary $G_i$, and post-gate compression change $c_i$, the error vector obeys

$$
e_{i+1}=G_i e_i+(G_iR_i-R_{i+1})+c_i .
$$

Local errors can add coherently or cancel. Neither a sum of squares nor small individual CMI losses certify a global error. If both adjacent checkpoints pass, the triangle inequality gives $d_* < .02+\|c_i\|_F$ for the **same** support and one intervening gate. Use this exclusion only on the same reference path. A product of overlapping unitaries can act on a larger union.

## Frozen algorithm

The [old sweep](../causal_sweep_lift/solver.py) limits its third-moment correction to four exterior columns. The [pilot](pilot.py) and [selected policy](policy.py) instead represent a Hermitian train by real coefficients in the local orthonormal operator basis $E_{00}, X/\sqrt{2}, Y_{\rm Pauli}/\sqrt{2}, E_{11}$. A real orthogonal transformation on the resulting $4^w$ coordinates extends complex-linearly to a unitary on the paired Hilbert space. The implementation returns this complex action too. It enforces Hermiticity before compression. Positivity is tested separately.

For a channel on $d$ consecutive sites, measure the Frobenius change of the canonical $d$-site block under its supplied superoperator. This is a size indicator on the amplitude. It is distinct from physical CMI. The default width is $\min(5,N-1)$. For indicator below $4\times10^{-5}$ shrink toward $\max(3,d+1)$, and below $4\times10^{-6}$ toward $\max(2,d)$. Center the interval and clamp at open boundaries. The benchmark gates fit within the cap. The method assumes that the supplied microscopic support fits. Width six in the physical loss test is fixed independently.

Flatten the canonical window to $A$ of shape $4^w\times(\chi_L\chi_R)$. Diagonalize the smaller Gram matrix. Retain at most 20 joint directions with discarded norm target $3\times10^{-5}$, logging the actual omitted norm. In the tall case store $B=AQ$ with orthonormal right vectors $Q$. In the wide case use $B=U\Sigma$ and omit the history correction. A single column also bypasses that correction. The smaller representation serves the fit alone.

With history, the input for prediction is $B+EQ$. Convert columns to Hermitian matrices $B_a$ in the physical frame. Put $D=\sum_a B_aB_a^\dagger$, $H=\sqrt D$, $C=\Phi(D)$, and use the [supported response](../predictor_drift_lift/response.py)

$$
\sqrt C\,T_a+T_a\sqrt C=\Phi(B_a H+H B_a).
$$

Divide on supported eigenspaces, cutting eigenvalues of $C$ below $2\times10^{-14}$ of its largest, and setting unresolved null-null components to zero. With $M=\sum_a T_aT_a^\dagger$, solve $MF+FM+10^{-7}F=C-M$ and add $(FT_a+T_aF)/2$ with combined correction norm capped at .03. Convert to real columns $T$. Fit the actual **uncorrected** $B$ to $T$. On the joint orthonormal span $P$ of $[B,T]$ use the polar factor $O$ of $(P^\top T)(P^\top B)^\top+10^{-8}I$. The applied map is $G=I+P(O-I)P^\top$ on **every** column of $A$. Thus fitting compression cannot directly drop exterior columns from the state.

Split the transformed block by sequential SVD, sharing a squared tolerance $(3\times10^{-5})^2$ over the internal cuts with rank cap 32. If the initial SVD driver fails on finite inputs retry the same matrix with `gesvd`. Reject invalid normalization. For discarded squared mass $u$ and retained norm $b$, the normalized compression displacement is $\sqrt{u+(1-b)^2}$. Rank caps can exceed the requested tolerance. No sign or unitary alignment follows.

### Residual memory and pseudocode

Form $E=(T-A_{\rm post}Q)Q^\top$. Store it only for $2\times10^{-7}<\|E\|_F<.01$, clipping its norm to .003. Reuse for the same window or a shift by one site to the right. For a shift, contract with the adjoint of the emitted left core and append the new right core. The incoming message can cross at most five successive updates. Reset on a coherent gate, incompatible window, cut-crossing center move or unavailable projection. This relies on private ownership of the train. An external gauge mutation requires clearing the message. The operation log is retained for measurement and never searched by the policy.

```text
initialize real paired vacuum and empty memory
for each physical operation in order
    if unitary
        conjugate the canonical block, split and clear memory
        continue
    choose width from local superoperator displacement
    invalidate any history whose exterior frame would change
    canonicalize window and unfold all boundary columns A
    transport valid residual E to this window
    B, Q = compressed joint exterior basis of A
    T = supported response plus marginal correction on B with available E Q
    G = regularized polar fit of B to T on their joint span
    apply G to A and log the unitarity defect
    split and normalize, charge displacement, update circuit depth
    store clipped projected mismatch if eligible
```

A fit at fixed $w$ still needs the entire current boundary matrices. The Gram work scales as $O(ab\min(a,b))$ for $a=4^w,b=\chi_L\chi_R$. The state and one live residual use $O(N\chi^2)$ and $O(ab)$ storage up to local factors. Local matrices and the workspace grow exponentially with width. The log's `scratch` is an estimate, excluding Python, LAPACK and instrumentation. `query` counts the union of fresh fit intervals per update. The old center and the query give the span `with_gauge`. The residual alone can involve up to five more sites than its present window. The train and center carry information from all earlier operations. A whole-chain canonicalization remains possible. There is no dense full-chain fit fallback in this policy. `full_fit` counts retained arrays with at least $4^N$ entries, including redundant coordinates. Small support by itself says little about memory locality.

## Independent scoring

On small paths [harness.py](harness.py) evolves a separate physical matrix in the ordered split circuit. It calculates positive roots at each mixture and conjugates roots on coherent factors. A second path evolves each spin segment by exponential action, then applies the prescribed refreshes. Record the split error, the solver's distance against each applicable root and their maximum plus $2\times10^{-6}$. Bath reconstruction starts from a copy of the continuous spin reference. Comparing the split path with the continuous path measures splitting independently. Returning a rotated test to the original physical coordinates applies the known basis change to both indices. It does not fit any phase. The large bare observer covers only its supported prefixes.

For 17 screened spins use [the density derivation](ranked/CERTIFICATE.md) and [the lift scorer](cert/score.py). The common continuous Taylor observer supplies a density approximation $\widehat\rho$ with a cumulative error $\epsilon$ in unnormalized Pauli coordinates $f$ satisfying $\|f(A)\|_2=\sqrt{2^N}\|A\|_F$. The independent split observer evolves [a separate density train](physical/pauli.py) with cap 48 and tolerance $10^{-10}$ and charges its discarded norms. The initialization reference is analytic. At each subsequent mixture and spin endpoint, round a **copy** of the candidate to $Z$ for scoring, charging its entire Frobenius tail $c$. This observer uses cap 12 in $.23\le t\le .66$ and 8 elsewhere. The solver is unchanged.

Choose a positive product weight $Q$ from dominant paths on blocks of lengths $(4,4,4,5)$, $(5,4,4,4)$ or $(6,5,6)$. Require $r\ge\|I-Q\sqrt{2^N}Z\|_{\rm op}$ with $r<1$. Similarity to a Hermitian congruence implies $Z>0$. With invertible single-site product $W$, let $d=\|f(W(Z^2-\widehat\rho))\|_2$, $p=\|Q\|_{\rm op}$ and $s=\|QW^{-1}\|_{\rm op}$. The Sylvester inequality in the linked derivation and the triangle inequality give the guarded distance

$$
\|Y-\sqrt{\rho}\|_F+2\times10^{-6}
\ \le\ c+\frac{s d+p(\epsilon+2\times10^{-9})}{1-r}+2\times10^{-6}.
$$

Use double precision with $10^{-12}$ added to the nonnegative squared residual after checking cancellation, and $10^{-8}$ for the leading-path correction. The [phase replay](cert/phase.py) found maximum correction $7.34\times10^{-15}$ or less over all 4,182 evaluations, minimum leading eigenvalue .04929 and zero imaginary gauge leakage. The largest $r$ was .43034. A coherent prefix between evaluations transports the split error isometrically, paying its measured compression change, gate defect and $10^{-11}$. The guard travels with the bound. The argument tolerates a signed candidate and explicitly pays to reach the positive witness. All checks are numerical, with no directed rounding or claim of formal floating-point certification.

The loss survey has its own independent resource ledger. Its 17-site cap-112 entropy job and the signed trajectory checks answer separate questions. Sharing the continuous density trace between the two solvers saves actual work. Each grade charges the full cost. Observer development included an [inconclusive block pilot](cert/pilot.log) and [compression trials](cert/compression.log). Block choices may use observer residuals because they cannot affect the states being graded.
