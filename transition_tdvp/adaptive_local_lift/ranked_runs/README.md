# Fresh ranked S-II-P comparator

[Solver costs and bounds](summary.csv) · [Physical layers](clocks.csv) · [Spin checkpoints](spins.csv) · [Raw files](data/) · [Audit](audit.py)

All simulations here used the pinned clean checkout of `207591a1bc8339f9ba1346a53b7e9dfcaa934968`. Every solver call used unchanged `ranked.Policy()` with the actual `evolve` and `expose` entry points. The primary grid ran through the reviewed `new` adapter. The audit checks individual loaded SHA-256 digests, original Git blob IDs, the policy, clocks, guards, channel order, accounting and pass decisions. This is separate from checking the previous archive.

## Results

Both couplings passed all five-, seven- and nine-site complete A+B protocols. The 17-, 33- and 65-site uncoupled controls also passed. At nine interacting spins the solver took 343.20 s for A and 701.80 s for the twelve B layers. Observation added 25.60 s. The largest guarded signed error was 0.41657%. [The first rotated holdout](data/rotated_829617/summary.csv) passed A through 1.2, with 0.26435% guarded error in 28.28 solver seconds. [The second holdout](data/rotated_1031837/summary.csv), reserved for the revised policy, also passed A through 1.2 with 0.25085% guarded error in 33.96 solver seconds. These are single fresh-process measurements on a shared host.

Larger interacting probes use separate A and per-layer limits. Every reached B clock starts from that trajectory's own A checkpoint, including after earlier failures. A passed through .2 at 11 and 13 sites, but the .2 bath stopped on time after 2/5 and 0/6 channels respectively. At 17 sites the dense sequence reached .19 before timeout. A passed consecutively through .12 and definitively lost accuracy at .13. At .01 the 17- and 25-site probes passed A and all B channels. The 33- and 65-site B layers reached 11/16 and 6/32 within 60 s. At 65 sites the A input already exceeded 1%.

The clock table gives cumulative A cost, incremental B, standalone A plus that B and amortized A plus all B so far. Each includes construction, retries and accepted solver work. Incomplete layers count their failed work. `a_error` and `b_error` are endpoint distances. `a_upper` includes all earlier spin steps and `b_upper` covers every prefix of that layer. `instant_upper` combines those two and `upper` also charges earlier layers. `verified_to` requires consecutive complete layers. `physical_status` grades only the available states. A passing bracket on an interrupted attempt gives no completion credit. Observation times and process peak RSS cover the whole run and must not be summed over clock rows. Summary times include failed A work. Supplemental offline refinement costs are separate, including exploratory attempts. A first 13-site attempt failed during observer export after A, recorded [separately](unscored.csv) with 68.39 solver seconds. The corrected observer required a fresh solve. No scores from the unobserved attempt enter the table.

## Independent reference refinements

At 13 sites the [dense Taylor observer](../../rank_controlled_siip/reference/README.md) was extended to six cells. [The export adapter](dense13.py) controls numerical rank in the reference tensor train. The exact difference to its re-expanded dense root is added to the uncertainty. [Eighteen checks](observer.csv) cover nine-site direct physical roots and a six-cell independent Chebyshev expansion, including partial bath exposures. The latter is a consistency check. Accuracy credit comes from the Taylor remainder, signed conversion and export ledger.

At 17 sites and .12, the first weighted estimate allowed 1.01145%. A supplementary calculation uses the same full-generator density and a trial of bond 24. To charge the distance to the original proposed root, add their measured QR distance. For the compressed density residual $E$, choose positive trace-one matrices $G_L,G_R$ on the two four-cell halves. By trace duality and Cauchy–Schwarz,

$$
\|E\|_1\le\|(G_L^{-1/2}\otimes G_R^{-1/2})E\|_F .
$$

For fixed right weight, the left update uses the normalized positive square root of the reduced row Gram matrix after weighting the right. A small identity term ensures invertibility. Each iterate gives a valid upper bound. The [block implementation](paired_weight.py) contracts the two halves in exchange sectors. [Tests](ranked_test.py) compare direct dense trace norms, paired contractions, product inputs and rotated complex data. Neither the trajectory nor any solver tolerance changes. Charging density Taylor and compression losses, sign defect, dual bound, trial displacement and guard gives **0.96523%–0.99769%** at .12, then a lower bound of 1.05176% at .13. These use the common double-precision guard, without interval arithmetic.

The audit retains the [alternate proposals](refine.csv), [higher-rank fit](higher.csv), [two-cell weights](grouped.csv), [earlier prototype](prototype.csv) and [final weights](paired_weight.csv). The prototype used a transposed Gram matrix in the weight selection. It counts in observer cost only. The corrected update agrees with direct pair contractions. Replay the prototype by replacing `other @ m` with `other.T @ m` in a disposable copy of `paired_weight.py` and changing its output to `prototype.csv`.

## Reproduce

From the project root with the [reviewed environment](../../rank_controlled_siip/README.md), use one BLAS thread. The default audit checks the distributed data. Fresh replay uses a full clean clone at the comparator revision. Keep the outer repository root as the working directory for analysis.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
p=transition_tdvp.adaptive_local_lift.ranked_runs
R="$PWD/transition_tdvp/adaptive_local_lift/ranked_runs"
python3 -m pytest -q -p no:cacheprovider "$R"
python3 -m "$p.audit"
work=$(mktemp -d)
git clone --quiet --no-checkout . "$work/pin"
git -C "$work/pin" checkout --quiet --detach 207591a1bc8339f9ba1346a53b7e9dfcaa934968
(
    cd "$work/pin"
    for case in primary_9_0.5 primary_5_0 primary_5_0.5 primary_7_0 primary_7_0.5 primary_9_0 large_17_0 large_33_0 large_65_0
    do
        python3 -Bu transition_tdvp/rank_controlled_siip/run.py new "$work" "$case"
    done
    for n in 11 17 25 33
    do
        python3 -Bu "$R/early.py" "$n" "$work"
    done
    python3 -Bu "$R/dense13.py" "$work"
    python3 -Bu "$R/extra.py" 65 "$work"
    python3 -Bu "$R/extra.py" hold "$work"
    python3 -Bu "$R/holdout_v2.py" "$work"
)
python3 -m "$p.validate" --run
for method in refine higher grouped paired_weight
do
    python3 -m "$p.$method"
done
python3 -m "$p.audit" --root "$work/new"
```

Fresh replay regenerates the local summaries. Times and timeouts can differ. The nine-site case did not need the predeclared 2,400 s repeat. To replay the original failed observer attempt use `early.py 13` in a separate scratch location. The distributed audit expects the inventory and reached clocks from this host.
