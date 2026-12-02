# Uniform onsite gain in the open fermion pump

Adding an independent creation jump $\sqrt{\gamma}\,c_j^\dagger$ at every site removes the dark orbital of the original open pump. The benchmark uses $\gamma=1$, compares to the original $\gamma=0$ pump and includes a weaker $\gamma=0.25$ at 16 sites. The adjacent jumps $c_j^\dagger+c_{j+1}^\dagger$, unit rates, site order, Jordan–Wigner strings and initial physical vacuum are unchanged. [Original model](https://arxiv.org/abs/2610.18983) · [Modified physical-site solver](pump.py)

## What the modification controls

Let $A$ have rows $e_j+e_{j+1}$. Uniform gain changes the one-particle rate matrix to $\Gamma=A^TA+\gamma I$. Its rates are $\lambda_k=\gamma+4\sin^2(k\pi/2N)$ for $k=0,\dots,N-1$. The staggered mode now fills at rate $\gamma$. After rotating creation jumps to these orbitals, the generator on $|S\rangle\langle T|$ is triangular in the sum of the occupations. Its diagonal decay rate is half the sum of all missing-orbital rates on the two legs. The smallest nonzero rate is $\gamma/2$ on unrestricted operators and $\gamma$ in the even sector containing the vacuum density. The unique stationary state for $\gamma>0$ has every orbital filled.

From the vacuum the exact positive square root has normalized hole/particle amplitudes $a_k=\exp(-\lambda_k t/2)$, $b_k=\sqrt{1-\exp(-\lambda_k t)}$. This gives an independent signed benchmark at any finite $N,t$. Its global distance to the stationary product is $\sqrt{2(1-\prod_k b_k)}$. A physical gap alone does not bound the condition number of the root Sylvester equation. At $t=1,\gamma=1$, $\log_{10}\kappa(X)=\sum_k|\log_{10}(a_k/b_k)|$ is 4.50, 9.48, 19.45 and 39.39 at $N=8,16,32,64$. The conditioning of a particular restricted tangent matrix can be better.

## Numerical evolution and verification

1. Apply the finite-time channel once to the vacuum to open rank on the positive branch. Diagonalize the physical bond-jump matrix, add the onsite rate on *every* orbital and rotate the short-time root back with adjacent paired-site Givens gates. Count the actual gate tails and final displacement.
2. At each smooth stage build a two-site physical Hermitian frame $B$ from the current stored $X$. Add the onsite gain and both losses to the fixed-bond Lindblad MPO. Contract $B^*\mathcal L_\gamma(X^2)$ directly and solve $B^*\{X,Bv\}=B^*\mathcal L_\gamma(X^2)$ with the inherited trust-constrained Krylov correction. The current-root predictor uses measured particle and cross moments on **all** orbitals, the shifted $\Gamma$, and a numerical-range pseudoinverse. The empty-dark projector is disabled for $\gamma>0$. A control at $\gamma=0$ restores the original bright-mode predictor and dark projector. Remove the radial velocity, integrate in $\sqrt{t}$, then Hermitianize, truncate and normalize the stored MPO.
3. For a gated path, export an independent upper-bounded physical-site approximation to the known finite channel on the **initial vacuum**. The oriented Gaussian Slater construction obtains site Schmidt spaces without Fock enumeration. If its export error is at most $r$, and its distance to the proposed signed root is $d$, then $[\max(0,d-r),d+r]$ contains the physical signed-root error. This exact-arithmetic result is evaluated in binary64. The checker is specific to this soluble model. It can veto the proposed step, but neither the reference nor its covariance enters the force or replaces the stored $X$. It bounds every accepted stored endpoint. The tests include wrong signs, independent dense Lindblad integration and random complex Hermitian force residuals. [Checks](pump_test.py) · [Schmidt construction](../coherent_long_time/pump_schmidt.py)

At fixed rank, the smooth sweep uses $O(N\chi^2)$ coordinates, with a physical-dimension prefactor, and bounded TT transfer costs per site. The predictor's orbital arrays, cut factorizations, opening gates and verification have additional polynomial costs in $N$. The path journals account for physical evolution, the acceptance checker and offline scoring separately. The physical wall budget excludes checker and offline observer time. On a wall-censored run the reported physical time is a lower bound because a partially executed stage can expire before emitting a receipt. The independent small-chain observer reconstructs the root from Fock-space minors of cosine-mode orbitals through six sites. At larger sizes the independent calculations use bounded Schmidt MPOs, signed intervals and single-cut spatial floors.

## Matched times, ranks and accuracy

With $\gamma=1$, state/work bonds 4/6, midpoint steps and two Krylov corrections, every size reached $T=8$. Offline errors cover the common grid, with every-step direct scoring at four sites.

| Sites | Signed peak upper | Signed error at $T=8$ | Physical evolution seconds |
|---:|---:|---:|---:|
| 4 | 0.02686 | 0.01359 | 0.42 |
| 8 | 0.07986 | 0.01927 | 0.99 |
| 16 | 0.24782 | 0.10743 | 2.10 |
| 32 | 1.41541 | 1.40837 | 4.56 |
| 64 | 1.41425 | 1.41421 | 8.68 |

For the same low-bond grid at $\gamma=0$, signed peak uppers at $N=4,8,16,32$ were 0.05186, 0.15872, 0.28823 and 0.71281. At 16 sites $\gamma=0.25$ gave 0.24972 and $\gamma=1$ gave 0.24782. Removing the necessary support retraction from the $\gamma=0$ control at 16 sites raised its peak upper to 0.50508. These matched comparisons show that lifting the dark mode helps several finite sizes and does not guarantee a better trajectory at every size.

At $N=64,t=0.125$, the bond-four trajectory's signed error exceeded 0.72756. The best single-cut floor was 0.00200 and a normalized bond-four approximation had error at most 0.01296. At $t=8$ the evolved error exceeded 1.41421 while a bond-four approximation of the same physical root achieved 0.00406. At $T=24$ the 64-site exact root was within $1.26\times10^{-5}$ of the stationary product, and the evolved error was still 1.41421. At $N=32,T=8$, increasing the state/work bonds to 12/18 in a midpoint run yielded terminal error 1.30144, against an attainable bond-12 spatial error of $1.62\times10^{-5}$. The achievable errors constrain the **spatial** optimum at the stated time. The large accumulated excess also includes the history of prior cuts, projected integration and the finite force solve. [Matched signed bounds and realized ranks](results/pump_compression.csv)

Under a $10^{-3}$ endpoint gate with bonds 16/24, fourth-order steps and the same mesh, the four-, six- and eight-site paths all reached $T=8$, with maximum accepted bounds 0.00016944, 0.00054201 and 0.00086612. Extending the entire eight-site path from vacuum to $T=24$ preserved that 0.00086612 maximum. At this time its exact distance to the filled product was $6.23\times10^{-6}$. On the eight-site finer mesh through 8 the maximum fell to 0.00040190. Twelve sites on that same finer mesh reached $T=8$ with maximum accepted bound 0.00099913, using 64 accepted steps and two retries. Its physical solver took 243 s and its checks took 12.6 s on the shared host. The original $\gamma=0$ pump, with the same eight-site settings and restored dark support, reached only 0.169275 before its $10^{-3}$ gate exhausted retries. This comparison charges the model-specific positive opening and the entire transient.

At storage/work bonds 12/18 with the same midpoint proposal, eight and 16 sites completed $T=8$ at a 0.01 target. The 16-site guard accepted 91 endpoints and rejected 95 proposals. At these same physical settings without the error gate the independently observed peak was 0.09761. Reducing the physical step upon a rejected proposal materially improved the final path. Even on 16 sites the controlled physical solve took 78.8 s plus 18.1 s for verification under shared load. At 32 sites the same guarded configuration reached 0.06520 under a 180 s physical solver budget. At 16 sites the fourth-order 16/24-bond path reached $T=8$ with maximum 0.008820 and no rejected steps. At $N=16$ the finer $10^{-3}$ run reached 0.76231. Its final proposed root at 0.77586 had a signed lower bound of 0.00100187, which exceeds the target. At $N=32$ the 16/24-bond fourth-order run reached 0.26480 under its 260 s evolution budget with a maximum accepted bound below 0.00945. At $N=64$, bonds 12/18 passed $10^{-3}$ through 0.004121 and bonds 8/12 passed $10^{-2}$ through 0.032. Both 64-site accepted prefixes consumed their physical work budgets. The fixed-bond work measurements and the cost of maintaining a specified global error describe different scaling questions. [All cases, including incomplete runs](results/pump_summary.csv)

## Reproduction

From the repository root, the following commands replay the principal matched and gated tests. The archive contains 36 connected cases, 29 completed requested horizons, 18 guarded runs, 11 completed guarded horizons and 4,658 physical force stages. Ten stored numerical roots exactly reproduce their published signed interval endpoints. [Verification receipt](results/pump_verification.json)

Each case has the full physical, numerical and verification settings in its compressed JSON journal. Other archived case names can be passed directly to the driver. The programmatic entry is `pump.evolve(config, times, target=..., witness_bond=...)`. Every yielded proposal includes its actual physical time, accepted root and receipt. A rejected proposal returns the previous accepted root. [Study driver](pump_study.py) · [Archive verification](pump_verify.py)

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.offcritical_siip
python3 -m "$m.pump_study" fixed4 fixed8 fixed16 fixed32 fixed64
python3 -m "$m.pump_study" gapless4 gapless8 gapless16 gapless32 gapped_weak16
python3 -m "$m.pump_study" gate4 gate6 gate8 gateprecise_8 matched_gapless8
python3 -m "$m.pump_study" gate1pct_8 gate1pct_16 gate1pct_32
python3 -m "$m.pump_study" aggregate
python3 -m "$m.pump_verify" --save fixed16 gate4
python3 -m pytest -q transition_tdvp/offcritical_siip/pump_test.py
~~~
