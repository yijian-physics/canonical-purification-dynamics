# Sensitivity to the rank cap on the interacting 17-site chain

Only stage A is tested, with interaction 0.5. The two supplementary runs use
the same frozen solver and requested clocks through 1.2 as the primary stress
run. The sole policy change is the cap on accepted bond dimensions. It also
changes truncations during the opening, where temporary ranks are limited
to the smaller of 12 and the selected cap. No clock was inserted. We compare
at exactly equal accepted times without interpolating adaptive steps.

At each endpoint the observer builds an independent one-step Strang root
after evolution. The score is the Frobenius distance to that root, with
the signed amplitude retained. The score plus the reference radius bounds
the distance to the physical root. A difference between scores measures
sensitivity to the cap, and can underestimate the distance between two
solutions. The bounds here cannot establish convergence of the physical error.

## Last shared endpoint

At $t=0.024736842105263158$ the reference radius is 0.073591. Elapsed
seconds and peak root rounding losses cover the prefix through this endpoint.

| Cap | Actual bond | Score | Upper bound | Peak rounding loss | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 0.0043954 | 0.077986 | 3.17e-4 | 4.91 |
| 16 | 16 | 0.0043361 | 0.077927 | 7.59e-5 | 28.89 |
| 80 | 25 | 0.0039537 | 0.077544 | 2.37e-5 | 51.80 |

Larger caps reduce peak compression loss at this clock. The score still
changes by 0.0003824 between caps 16 and 80, more than between 8 and 16.
At 0.01 the cap-16 score is slightly lower than the cap-80 score. The
data do not establish monotone convergence. All three runs first lose the
1% certificate near 0.007445, when the reference radius alone exceeds 1%.

## Resource limits

| Cap | Accepted steps | Last time | Solver s | Observer s | Peak RSS MiB | Stop |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 43 | 0.699547 | 50.01 | 0.815 | 82.9 | Time budget |
| 16 | 12 | 0.101006 | 90.01 | 0.263 | 102.5 | Time budget |
| 80 | 7 | 0.024737 | 71.24 | 0.117 | 440.5 | Source workspace limit |

At cap 8 the continuous trajectory reaches ln 2. Its score there is 0.94094
with a radius of 1.41422, too uncertain to assess physical accuracy. No
stage B reconstruction is run here. These are individual resource probes
under concurrent load. The requested budgets differ and none of the runs
passes, so these timings cannot support a speedup claim.

## Reproduction

Run from the checkout root. The primary cap-80 stress run in
[crossing_data](crossing_data/stress_candidate_17_0.5_0/) supplies the
comparison. Running the first Python command again replaces those primary
measurements. Each subsequent cap run generates fresh scores for every
endpoint, including initialization. The build step writes
[matched.csv](rank_data/matched.csv) on primary clocks and omits missing
entries. The final command alone audits the saved outputs, recomputing
radii, checking accepted steps, source and policy consistency, resource
records, reported bounds and the comparison table. Scores themselves
require the solver replay because state tensors are discarded. Wall-clock
cutoffs may change the number of accepted steps.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m transition_tdvp.adaptive_spatial_siip.crossing 17 0.5 --mode stress --spin-only --seconds 180
python3 -m transition_tdvp.adaptive_spatial_siip.rank_check --cap 8
python3 -m transition_tdvp.adaptive_spatial_siip.rank_check --cap 16
python3 -m transition_tdvp.adaptive_spatial_siip.rank_check --build
python3 -m transition_tdvp.adaptive_spatial_siip.rank_check
```
