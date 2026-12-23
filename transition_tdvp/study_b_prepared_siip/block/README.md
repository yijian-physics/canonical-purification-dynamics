# Fixed-block projected Sylvester diagnostic

[Cold attempts](summary.csv) · [All traces](logs/) · [Implementation](galerkin.py)

This independent ablation followed the main policy freeze. It uses only supplied small inputs, with **no spin preparation charged**. Each worker has 30 solver seconds, one BLAS thread and a 2 GiB ceiling. These are single diagnostic timings. The arm never dispatches to an orbit shortcut. No result here selected the main controller.

## Contractions

Convert the input to a real Pauli train and use the existing rank-tail compressor with cap 64 and relative tolerance .0002. The conversion, compression, changes of gauge, projected solves, normalization and final MPO all enter the clock. Freeze both orthonormal exteriors outside the proper channel block. In the Hermitian exterior bases $A_a,B_b$, store the trial amplitude as coefficients $X_{ab}$ that are small physical matrices on the block. The two exterior environments are $L_{acd}=\mathrm{Tr}(A_a A_c A_d)$ and $R_{bef}=\mathrm{Tr}(B_b B_e B_f)$. Contract

$$
T(X,V)_{ab}=\sum_{c,d,e,f}L_{acd}R_{bef}X_{ce} V_{df},
\qquad K_X V=T(X,V)+T(X,V)^\dagger.
$$

The adjoint acts inside each block. The projected target for input $Y$ is $b=\Phi(K_Y Y/2)$, since the supplied map acts within the block and commutes with the exterior projection. Starting at the normalized combination $\sqrt{1-p}Y+\sqrt p U Y U^\dagger$, solve $K_X\delta=b-K_X X/2$ using up to 25 CG iterations with relative threshold .0005 per correction. Stop a CG iteration at nonpositive curvature and retain its last iterate. The default diagnostic tries up to three corrections, ending early at projected relative residual below $10^{-6}$. Normalize and split with TT-SVD at tolerance .00001 and cap 80. Neither a dense global matrix nor a Sylvester matrix is formed. A proper interval can still span all $4^N$ real coordinates, as the seven-site central three-site block does here. This limits scalability.

Cache the contraction of $L$ with the current $X$ only inside a correction. Between maps reuse prefix and suffix environments while every exterior core, including its shape, matches the stored copy exactly. Rebuild from the first mismatch. The Jacobi option divides each physical matrix element by the sum of the two diagonal left-action entries, floored at .0001 times the largest absolute sum. This is an approximation on the Hermitian block.

## Evidence

| Input | One Newton | Two Newton | Up to three | Jacobi, up to three |
|---|---:|---:|---:|---:|
| Seven, .5 critical second | .5294% | — | .000205% | 5.355% |
| Seven, 1.4 interior | .5973% | — | .000210% | .000206% |
| Nine, .5 critical second | .5323% | .07083% | 3.179% | — |
| Nine, 1.4 critical second | — | .4300% | .4299% | — |
| Nine, 1.4 interior | — | 1.675% | 3.643% | — |

These are guarded peak signed distances. Every cold row is scored independently. The two-step ablation was added after seeing the third-step failure at nine sites. There the .5 third CG solve ended with relative residual 1.12. The full density defect was only .1305% despite a 3.179% signed miss. On the seven-site critical second, Jacobi stopped on nonpositive curvature. The low-loss nine-site control at .65 passed both variants at .0142%. Widening to four sites on the seven-site isolated probes retained passing accuracy while reaching full coordinate count.

In the seven-site .5 critical layer, the three-map path passed at .2410% in 1.35 s. It reused four exterior cores. Rebuilding from scratch gave the same error in 1.04 s. At .2 both passed at .00685%. Reusing the stationary CG contraction gave .66 versus .96 s for the seven-site isolated critical second, and 1.32 versus 1.09 s on the interior probe. There is no consistent measured cache advantage.

## Replay

After [bank generation](../bank/README.md), use its thread settings from repository root.

~~~sh
D=transition_tdvp/study_b_prepared_siip/block
d=transition_tdvp.study_b_prepared_siip.block
shasum -a 256 -c "$D/initial.sha256"
python3 -B -m "$d.audit"
python3 -B -m pytest -q -p no:cacheprovider "$D"
~~~

In a disposable export, preserve the old outputs and run the fresh measurements with the same bank. The runners skip existing attempts.

~~~sh
mv "$D/logs" "$(mktemp -d)/old"
mkdir "$D/logs"
python3 -Bu -m "$d.run"
python3 -Bu -m "$d.more"
python3 -B -m "$d.audit" --write
~~~
