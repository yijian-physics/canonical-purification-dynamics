# Where a looser Newton tolerance creates extra bond directions

On the 65-site interacting layer at $t=0.001$, the discrepancy starts on **channel 1**. Both runs enter with the same numerical spin root, with bond four on all cuts. After the first correction the relaxed trial has rank five on cuts after sites 2 and 3, counting from one. The strict trial transiently reaches five on the second of these cuts only. At the end of the channel the relaxed result retains both extra directions, while the strict result has returned to rank four everywhere. The [first replay from the same input](data/pilot_retry_120/calls.csv) changes the root by $8.27\times10^{-6}$ and matches the fixed strict result by tensor digest. Every comparison below uses $V=0.5$.

## Controlled intervention on the reviewed solver

Each arm computes A anew from the prescribed all-zero word. Input hashes match across all six processes. The [calibration driver](pilot.py) varies only the B stopping rule in `scaling.Policy()`, or wraps the same kernel with [one retry](../../compact_siip/rank_retry.py). After a completed single-increment call with relaxed Newton corrections, a strict-tolerance miss and at least one interior cut with $r_{\rm out}^3 \ge 1.5 r_{\rm in}^3$, the wrapper repeats from the unchanged input with `inexact=0`. It takes the second result even when growth survives, charges both trials, and returns only the strict prefix on a resource stop. The diagnostic root distance is measured after the replay and cannot affect acceptance. Every repeated channel shares the original time limit. No channel number or physical time enters the rule.

The first 60 s trial of the reviewed default completed 29 channels. Strict and reactive solves completed all 32 in 30.85 and 42.96 s. All three were repeated with a 120 s limit. Results in this table are single full-layer measurements from the longer runs. They exclude the common A opening and independent observations. Shared host load varied substantially. The separate 65-site validation replay of the same default with a 120 s limit took 43.34 s with identical endpoint hashes.

| Tolerance | B seconds | Retained / work bond | Iterations | Actions | ms / action | RSS MiB | Guarded peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source-dependent default | 94.17 | 21 / 122 | 2,440 | 2,569 | 29.33 | 189 | 0.037551% |
| Strict throughout | 30.22 | 4 / 28 | 2,865 | 2,989 | 6.77 | 85 | 0.000757% |
| Retry on growth | 48.27 | 4 / 40 | 4,498 | 4,726 | 6.55 | 82 | 0.000757% |

![Bond, signed error and cumulative runtime by channel](downstream.png)

The [cost by channel group](data/pilot_groups.csv) explains why iteration counts alone are misleading. In channels 25–32 the default needed 713 operator calls and 66.19 s. Strict stopping needed 690 calls and 7.26 s, including a cheap final site update. Reactive retry cost 11.51 s over the same suffix. Of 26 repeated channels in the whole layer, none retained the large relative growth that triggered the retry. Rejected trials cost 20.39 s. Tightening proactively on small expensive-to-enlarge frames avoids these duplicate solves. The production solver combines the [rank estimate](../../compact_siip/sweep_tol.py) with the reactive backstop.

[Per-channel diagnostics](diagnostics.py) also test how well the largest projected relative residual tracks raw endpoint error. Over the 32 relaxed implicit channels, the Spearman correlation was 0.889. Across the 31 strict implicit channels, it was −0.055. The corresponding compression correlations were 0.855 and 0.483. These are descriptive correlations in a sequence with accumulated error, and cannot give a tolerance-independent accuracy certificate. The sharper test is the intervention on the very first channel, before the numerical inputs diverge.

## Small-cap calibration

At 17 sites and 0.01 the [cap-eight A run](../caps.py) provides the common spin input. Holding the B cap at eight also allows all eight channels to finish. The relaxed control took 8.56 s with guarded peak 0.17481%. The strict control took 8.02 s with 0.16005%. Peak single-mix losses reached $4.77\times10^{-4}$ and $3.26\times10^{-4}$. This [smaller-cap experiment](cap.py) changes the stored and velocity limits together. It is separate from the cap-80 validation.

## Physical validation

[Layer summary](data/summary.csv) · [Physical schedule and scoring](layer.py) · [Stress replay](probes.py) · [Audit](audit.py)

The two arms use their own independently integrated A histories. The [earlier trajectory bound](../../scaling_adaptive_siip/reference.md) applies at these short times. Each endpoint includes signed distance, a reference radius, and $2\times 10^{-6}$ for numerical error. The B layer restarts from the appropriate spin root at each time. The audit checks every state through that A checkpoint, bath input and accepted partial exposure. It requires the complete ordered layer and guarded accuracy below 1% for credit. Unfinished calls earn only the accepted prefix. The solver timer includes retries and failed work. In interrupted calls, solve counters can exclude a partially completed linear solve while action time includes work on it. Process peak memory can include earlier observers.

**The 17-site bath at 0.01 completed all eight channels**. The new A checkpoint cost 0.817 s, the B layer 1.202 s, plus 0.199 s to observe B. The highest B score came on entry. Its signed distance 0.0000973305 plus radius 0.0002989922 and guard 0.000002 gives 0.03983%. A and B retained bond four throughout this prefix. B used 979 Krylov iterations and 1,011 operator calls. The supplementary 240 s replay reproduced all submitted hashes. The reviewed solver started from a rank-18 A checkpoint costing 10.78 s and completed five channels in the longer attempt. This verifies one early layer and leaves the complete crossing open.

| Sites | Time | B budget, s | Reviewed B count | New B count | New A seconds | New B seconds | New guarded B peak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0.001 | 60 | 8/8 | 8/8 | 0.026 | 0.86 | 0.000453% |
| 17 | 0.01 | 60 | 2/8 | 8/8 | 0.817 | 1.20 | 0.03983% |
| 17 | 0.01 | 240 | 5/8 | 8/8 | 0.817 | 1.15 | 0.03983% |
| 33 | 0.001 | 60 | 16/16 | 16/16 | 0.043 | 4.38 | 0.000577% |
| 33 | 0.01 | 60 | A stopped | 12/16 | 3.43 | 60.03 | 0.42853% |
| 65 | 0.001 | 60 | 31/32 | 32/32 | 0.090 | 17.98 | 0.000757% |
| 65 | 0.001 | 120 | 32/32 | 32/32 | 0.090 | 17.50 | 0.000757% |
| 65 | 0.01 | 60 | A stopped | 10/32 | 12.28 | 60.02 | 1.09075% |
| 65 | 0.01 | 120 | A stopped | 14/32 | 12.28 | 120.01 | 1.09583% |

The 120 s repeats address the missed 65-site layer at 0.001. Only the new A reached 0.01 on the two larger chains. At 33 sites seven same-input retries cost 25.09 s in rejected work and growth survived all seven checks. Retained bond reached 18. At 65 sites the original split radius leaves the threshold unclear on A at 0.01. A [supplementary observer bound](phase.md) narrows the A error there to **1.00177%–1.02802%**. This confirms a loss of accuracy before B even begins. Both incomplete B attempts remain recorded.

## Reproduction

From the repository root with the [study setup](../README.md), use a fresh results directory. Use the root `work` containing the stress and cap outputs. Run the corresponding A experiments first if absent. Stress A directories are `$work/base` and `$work/new`. Their caches are `$work/cache-base` and `$work/cache-new`. The cap run below creates `$work/caps/8`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
p=transition_tdvp.rank_controlled_siip.bath
out=$(mktemp -d)
python3 -m transition_tdvp.rank_controlled_siip.caps "$work/caps" 8
for mode in default strict retry
do
    python3 -m "$p.pilot" "$mode" --out "$out"
done
for mode in strict retry default
do
    python3 -m "$p.pilot" "$mode" --seconds 120 --out "$out"
done
python3 -m "$p.cap" "$work/caps" --out "$out"
python3 -m "$p.cap" "$work/caps" --strict --out "$out"
for arm in base new
do
    for n in 17 33 65
    do
        python3 -m "$p.probes" "$arm" "$n" --spins "$work/$arm" --cache "$work/cache-$arm" --out "$out"
    done
    python3 -m "$p.probes" "$arm" 17 --spins "$work/$arm" --cache "$work/cache-$arm" --out "$out" --seconds 240
    python3 -m "$p.probes" "$arm" 65 --spins "$work/$arm" --cache "$work/cache-$arm" --out "$out" --seconds 120
done
python3 -m "$p.phase" --run --root "$out"
python3 -m "$p.audit" --root "$out" --spins "$work"
```

For the distributed records run `python3 -m transition_tdvp.rank_controlled_siip.bath.audit`, `python3 -m transition_tdvp.rank_controlled_siip.bath.diagnostics` and `python3 -m pytest -q transition_tdvp/rank_controlled_siip/bath`. The plotting command assumes all 120 s calibration layers completed. A replay on a slower machine can stop earlier.
