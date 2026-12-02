# Reference evolution, signed-root scoring and sector controls

The six-spin uniform-odd SWSSB reference uses the odd support of a sparse classical population generator. A separate eight-spin experiment starts from the model's locally perturbed stationary distribution. In both, the canonical root is diagonal in the physical $X$ basis with entries $\sqrt{p_i(t)}$. The open fermion pump reference diagonalizes the one-particle gain matrix and lifts its occupations to Fock space, retaining its exactly dark alternating mode. For S120 the scoring density is the commuting dephasing expression for an infinite-chain interval, including both crossing bonds. We take its positive matrix square root. The native auxiliary-spin test uses the signed embedding of the Gaussian fermion density, with a mixed auxiliary spin in each cell. [Model implementations](../coherent.py) · [SWSSB model](../swssb.py) · [Native spin embedding](../auxiliary_spin.py)

## Independent physical trajectory

A+ receives a second, independently computed density trajectory. The SWSSB implementation applies a dense matrix exponential to the odd-population generator from the common initial populations. The fermion, S120 and native-spin propagators form a sparse Lindblad superoperator from the finite set of physical jumps and apply its exponential to the common input. Each time query evaluates the same physical trajectory from zero and caches the result. Arrival of a root candidate, its sign and its bond have no effect on this propagation. A+ receives the density array. Root-only methods receive their own initial state, generator and rank-opening handler. Scoring takes place separately. [Independent propagator and check driver](references.py)

We checked a third implementation by applying DOP853 directly to the differential equation. The two tolerance pairs $(\mathrm{rtol},\mathrm{atol})$ were $(10^{-8},10^{-10})$ and $(10^{-12},10^{-14})$. Each table entry is the maximum Frobenius difference from the model scoring reference over the times listed. The root check compares the model root against the principal root of the independently propagated density. Its numerical support threshold was $4\epsilon\|\rho\|_{\mathrm{op}}$ in density units.

| Reference | Checked times | Density, exponential | Density, loose DOP853 | Density, tight DOP853 | Root, independent exponential |
|---|---|---:|---:|---:|---:|
| SWSSB, 6 spins, uniform odd, $\alpha=0.44$ | 0.2, 4, 8 | 8.03e−16 | 2.89e−11 | 1.39e−14 | 1.36e−15 |
| SWSSB, 8 spins, local preparation, $\alpha=0.44$ | 0.5 | 7.36e−17 | 2.18e−11 | 6.40e−15 | 2.02e−16 |
| Fermion, 4 sites | 0.001, 0.08, 0.5 | 1.21e−15 | 1.03e−10 | 3.15e−14 | 2.42e−15 |
| S120, 4 sites | 0.001, 0.08, 0.5 | 2.57e−16 | 5.09e−11 | 1.93e−14 | 3.29e−14 |
| Native spin, 3 complete cells | 0.04 | 2.99e−17 | 8.11e−17 | 9.91e−17 | 2.88e−15 |

All initial densities agreed exactly. The maximum absolute trace drift was $3.00\times10^{-15}$ for the model references and $4.44\times10^{-16}$ for the independent density arm. Its minimum eigenvalue was $-1.19\times10^{-16}$ over the tests. The SWSSB reference stayed entirely in the odd sector. The independent fermion state had absolute dark-mode weight below $7.2\times10^{-17}$. A random complex Hermitian test operator on the coherent models and a random odd-population input on SWSSB compared the assembled generator to the model action, with absolute residuals below $2.4\times10^{-14}$. Taking square roots of all positive eigenvalues, including roundoff-level weights in the nominally dark space, instead produced a $7.11\times10^{-9}$ difference on the four-site fermion case. This illustrates the distinct numerical resolutions of a density and its root. [Eleven measured comparisons](results/reference_checks.jsonl)

## Reproduction of the original baselines

A separate replay called the existing production drivers on their original grids, preserving their tensor gauges, normalization policy, Python/NumPy time arrays and force budgets. The replay covered 27 six-spin long-time SWSSB trajectories, 12 eight-spin local-relaxation cases at $\alpha=0.44$, six fermion bridge-off/on controls, 12 full-bond continuous coherent-model runs, three S120 force-budget controls, and three native spin runs. Across these 63 trajectories, all reproduced final CP errors, finite force flag counts, and the compared CMI, negativity and parity values matched the committed records to the precision stored. [Replay driver](replay.py) · [Original and repeated values](results/original_replay.jsonl)

## Scoring and representability

Write $X_-=(-X)_+$, $|X|=X+2X_-$, and $Y=\sqrt{\rho_{\mathrm{ref}}}$. The identities below use Hermiticity, $X_+X_-=0$ and a fixed vectorization phase:

$$
\|X-Y\|_F^2-\||X|-Y\|_F^2=4\operatorname{Tr}(X_-Y),\qquad
\|X-|X|\|_F=2\|X_-\|_F .
$$

Each score records the two residuals of these identities. It includes the physical trace norm (the full sum of absolute eigenvalues, with no factor of one half), Frobenius density error, trace minus one, witness distance, its slack above $\|X_-\|_F$, and the minimum root eigenvalue. Reference entropies and CMI use natural logarithms. The SWSSB buffer spans both sides of site zero and retains the full exterior, including the parity correlation. The coherent-chain buffers separate centered single-site ends, or single complete cells in the native spin realization. The observable calculation divides the represented density by its trace. Density and root errors use the stored tensors without additional rescaling. [Definitions](diagnostics.py)

Every reference cut records its Schmidt spectrum and the discarded tail at the specified bond. For diagonal roots the two nonzero physical site labels suffice and exactly zero rows/columns can be omitted. The stored count of implicit zeros reconstructs the full spectrum. The largest single-cut tail bounds the error from below. Direct sequential TT-SVD of the exact root at the same maximum bond supplies an achievable MPS approximation. Both its raw and normalized errors are reported. Positivity of this compressed approximation is a separate property. The TT-SVD error is an upper estimate for the unconstrained best bond-limited approximation.

## Parity checks and fixed-bond controls

The even-sector weight of $XX^\dagger$ is $\|P_{\rm even}X\|_F^2/\|X\|_F^2$. The support defect $\|X-P_{\rm odd}XP_{\rm odd}\|_F$ also detects occupied off-block columns. The score computes the error of $P_{\rm odd}XP_{\rm odd}$ after normalization when its norm exceeds $64\epsilon\|X\|_F$. Below this floor the projected error is null and the status records unresolved support. Root and density off-diagonal norms use the same physical $X$ basis as the classical generator.

Two truncations implement distinct interventions. The combined diagonal and odd-sector operation first drops coherences, then splits the two prefix-parity blocks of each unfolding, retaining the largest singular values across both blocks at a common bond cap. The parity-only operation projects onto $P_{\rm odd}XP_{\rm odd}$, preserving allowed coherences. Its TT-SVD keeps both bra and ket prefix parities as virtual charges. Conjugate charge blocks 01 and 10 retain their modes in pairs. The self-conjugate 00 and 11 blocks use real coordinates for the Hermitian involution. Maximizing the retained squared singular weight under these pairing rules at each cut preserves Hermiticity at a degenerate truncation. Both constructions have exactly zero forbidden entries and bond at most the requested cap. The stored norms and changes quantify the effect of these interventions. [Implementations](diagnostics.py) · [Regression tests](test_diagnostics.py)

From the repository root, reproduce the supporting records with:

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m transition_tdvp.exact_solver_comparison.references --out /tmp/tdvp_reference_checks.jsonl
python3 -m transition_tdvp.exact_solver_comparison.replay --workers 2 --out /tmp/tdvp_replay.jsonl
python3 -m pytest -q transition_tdvp/exact_solver_comparison/test_diagnostics.py
```
