# Physical S-II-P at 17, 33 and 65 spins

**Follow-up.** The [one-site spatial MPO update](CROSSING.md) passes the full schedule at all three sizes. The original trials below document the two-site MINRES baseline.

These are connected spin-only tests at $V=0$. The solver uses the [physical generator MPO](model.py) and the previous two-site projected MINRES force. The [observer](reference.py) is an independent bond-four dimer root, evaluated after the run at the opening and every accepted endpoint. The signed global peak must be below 0.01 including the $2\times10^{-6}$ observer margin.

The common `prune` setting below uses opening duration $5\times10^{-5}$ and the frozen `EXTENDED` controls. [All endpoint and cost tables](spatial_data/) include failures.

| Sites | Opening error after compression | Peak through .01 | Setup + opening (s) | Integration (s) | MINRES iterations | Missed / forces | Stored / work cap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0.000284 | **0.001006** | 0.015 | 1.79 | 679 | 1 / 38 | 7 / 16 |
| 33 | 0.000401 | **0.003550** | 0.026 | 4.18 | 760 | 4 / 30 | 8 / 16 |
| 65 | 0.000522 | **0.010130** | 0.053 | 14.09 | 1,058 | 9 / 42 | 8 / 16 |

The 65-site case missed the target at $t=.01$. The 33-site result is limited to a short evolution. At 17 sites, the jump-only opening at $10^{-4}$ passed through .01 but first exceeded 1% at .138566, reaching .015465 at .2. It timed out before 1.2, spending 103 of 111 integration seconds in MINRES. The exact root's static bond stays at most four. Large solve residuals, near-zero timesteps and numerical bond growth distinguish this limitation from a large static rank requirement.

## Variants and cost conventions

[The opening](spatial.py) takes the product vacuum, constructs a positive mixture containing the no-event outcome and every one-jump outcome, with weights $1-h\sum_j g_j$ and $h g_j$, and takes its positive root using the orthogonality of these distinct physical basis vectors. The duration $h$ is consumed once. Subsequent steps evolve the complete unsplit physical Liouvillian. No analytic velocity, marginal, parity label or symmetry reduction enters the solver.

* `coherent` conjugates this opening with each Hamiltonian term once, then compresses at cap eight. Nearly singular initial frames caused extremely short steps and large errors immediately after opening for all three sizes.
* `prune` adds a Hermitian opening compression at relative tolerance $5\times10^{-4}$. Positivity after numerical truncation is not assumed. Reducing $h$ from $10^{-4}$ to $5\times10^{-5}$ decreases the 17-site peak through .01 from .002403 to .001006. The 33-site peak changes from .003488 to .003550.
* `jump` omits the initial coherent rotations, including their omission in the observed error. `short` and `moderate` also cap MINRES at 8 and 16 instead of 48, respectively. Neither shorter solve fixed the scaling problem. At 33 sites their peaks through .01 were .01344 and .08137. These exploratory ablations leave the shared solver untouched.

The observer charges neither integration nor opening. The integration clock includes failed trials. The budget is checked between force calls, so a final call may exceed it. Cost tables count every completed force and include build, solve and compression times, peak process RSS, tangent size, work cap and force bond. Endpoint tables report cumulative calls and retries through the latest accepted step. Timeouts retain partial trajectories. Full negative spectra are unavailable at these sizes. The small signed distances bound the norm of the negative part by comparison with a positive root. These timings are single trials from independent single-BLAS-thread processes, some concurrent, so machine load and timeout endpoints can vary.

## Reproduction

From the repository root, allow separate processes for independent size cases. `spatial_audit` checks all nineteen histories, including the first failure and endpoint coverage.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for n in 17 33 65
do
    python3 -m transition_tdvp.dynamical_markov.spatial "$n" --seconds 135
    python3 -m transition_tdvp.dynamical_markov.spatial "$n" --seconds 110 --h .0001 --variant jump
    python3 -m transition_tdvp.dynamical_markov.spatial "$n" --seconds 60 --h .0001 --variant short --end .2
    python3 -m transition_tdvp.dynamical_markov.spatial "$n" --seconds 50 --h .0001 --variant moderate --end .01
    python3 -m transition_tdvp.dynamical_markov.spatial "$n" --seconds 43 --h .00005 --variant prune --end .01
done
for h in .0001 .0002
do
    python3 -m transition_tdvp.dynamical_markov.spatial 17 --seconds 50 --h "$h" --variant prune --end .2
done
for n in 33 65
do
    python3 -m transition_tdvp.dynamical_markov.spatial "$n" --seconds 52 --h .0001 --variant prune --end .01
done
python3 -m transition_tdvp.dynamical_markov.spatial_audit
~~~
