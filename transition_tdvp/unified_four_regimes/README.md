# Four regimes of canonical purification dynamics

**Both methods passed the two early layers. At the crossing S-II-P passed both layers, while the local lift first exceeded 1% on the second update for both couplings.** Spin preparation is excluded from every cost comparison.

[Vector PDF](four_regimes.pdf) · [450 dpi PNG](four_regimes.png) · [Per-map data](per_map.csv) · [Summary](summary.csv) · [Manifest](manifest.json) · [Raw trials](logs/)

![Four columns of physical loss, accumulated signed-root error and cumulative solver time for nine prepared spins](four_regimes.png)

**Figure 1.** Each column starts independently from the same physical root MPO for both methods, prepared from the vacuum on an unscreened open nine-spin chain at the indicated coupling and clock. $V=0$ decouples the model's dimer variables and retains physical $XX$ terms. At fixed $t$, update $k=1,\dots,4$ mixes the current density with its $X_jX_{j+2}$ conjugate, $j=2(k-1)$, with probability $1-e^{-t}$, exactly $1/2$ at $\ln 2$. Each method propagates its own outputs.

**Top.** Circles and squares show the decrease of physical conditional mutual information $I(S:E\mid W\setminus S)$ in nats, shared by both methods. $S$ is the two endpoints and $E$ is outside the centered, boundary-clamped window $W$ of width four or six. Small loss requires every update at that width to be at most $10^{-4}$. Shading marks large loss, at least 0.1. The log display floors 15 near-zero values at $10^{-6}$ nats. The CSV preserves the signed values.

**Middle.** Orange circles show the local unitary lift and blue squares S-II-P. Points give $100\lVert Y_k-\sqrt{\rho_k}\rVert_F$ in percent with no sign or gauge alignment. Each point measures the current accumulated error. The dashed horizontal line marks 1%. A cross marks the first failed prefix and colored dashes continue for diagnosis. A later improvement cannot restore a pass.

**Bottom.** Median cumulative solver wall time over four alternating cold pairs, with minimum–maximum bands. The clock starts with the common MPO in memory. Initialization and conversion enter point one. Every map includes gauge changes, fits, environments, retries, retractions and physical output as applicable. Spin evolution, shared root preparation and I/O, CMI, observation, grading and plotting are excluded. Crosses and dashes carry the middle-row failure status. All vertical scales are logarithmic and common within a row.

## Measurements

Each method cell gives **peak / final raw error (%)**, **first miss** (— for a pass), **median seconds** and **maximum output bond**. Times following a miss include diagnostic continuation through update four.

| Panel | $V$ | $t$ | Peak $L_4$ / $L_6$ in nats | Local lift | S-II-P |
|---|---:|---:|---:|---:|---:|
| (a) | 0 | .01 | .00006049 / .000002794 | .17064 / .11202 · — · .132 s · 256 | .08061 / .08061 · — · .236 s · 6 |
| (b) | 0 | $\ln 2$ | .23228 / .12036 | 29.998 / 15.485 · 2 · .103 s · 194 | .04683 / .02778 · — · .516 s · 7 |
| (c) | .5 | .01 | .00006049 / .000002794 | .17064 / .11202 · — · .147 s · 256 | .08063 / .08063 · — · .265 s · 6 |
| (d) | .5 | $\ln 2$ | .26544 / .14482 | 31.128 / 18.042 · 2 · .205 s · 256 | .20721 / .18119 · — · 1.846 s · 44 |

The maximum spans all physical bonds after each update. The lift caps only newly split internal bonds at 32. Exterior input bonds survive early updates. Its final maximum bonds are 13, 32, 13 and 32. [Summary](summary.csv) separates supplied, converted, maximum output and final bonds.

- In (a) and (c) the lift was faster by median paired factors of 1.79× (1.59–1.82) and 1.79× (1.79–1.82), respectively. S-II-P had the lower peak error. No speedup is assigned to a failed layer.
- In (b) and (d) updates 2 and 3 carry large $L_4$, but only update 2 carries large $L_6$. The lift used five sites throughout. Its actual interval loss on update 2 was .23228 and .25411 nats, respectively. On update 4 loss is small in (b) while the previous error persists. A low-loss final map alone is insufficient for an accurate layer.
- The two input roots at fixed time differ by .00030305 at .01 and .419828 at $\ln 2$ in Frobenius norm. The early inputs are nearly identical. Preparation time, channel strength and input structure all change between clocks. These four cases cannot isolate a causal effect of loss or establish size scaling.

## Verification and reproduction

The fetched [base](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/2773b478e520921a130bcafce18ab8e98d2fb159) is `research/study-b-prepared-siip`. [The harness](run.py) uses [convert](../interacting_scaling/regression/lift.py), one live [Local](../interacting_scaling/policy.py) with the published `new` settings (width 5, cap 32, 20 directions), and [projected expose](../study_b_prepared_siip/solver.py) with `Policy(orbit=False)`. All S-II-P calls logged `midpoint`. The four pairs run lift first, S-II-P first, lift first, S-II-P first, each trajectory in a separate process.

[Inputs](inputs.json) reuse both interacting bank entries and freeze the two new noninteracting TT-SVD exports. The critical interacting tensors are read directly from the existing bank archive. The largest signed reconstruction error was below $7.1\times10^{-14}$ and the largest lift round-trip discrepancy below $8.2\times10^{-15}$. A second full-basis Taylor calculation checked [all 20 states](independent.json) and [64 CMI windows](geometry.json), including the entropy-gain identity. Maximum root disagreement was $2.31\times10^{-8}$ or less. We use the repository's numerical dense-root convention, $\delta_R=0$, with the strict test $\lVert Y-R\rVert_F+\delta_R+2\times10^{-6}<.01$ on inputs and every accepted prefix. This guard is empirical. Tiny first-point errors below it should be interpreted cautiously. The guarded peak in (d) matches Study B at .207414%.

From the repository root use the recorded Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2 environment. Use pypdf for the separate export check. The archived audit reconstructs each saved [physical output](outputs/) and verifies the matching hash in every repeat. The fresh run writes to scratch and retains the original data. Different BLAS stacks can change tensor gauges. Wall times vary.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
export MPLCONFIGDIR="$tmp/mpl" XDG_CACHE_HOME="$tmp/cache"
D=transition_tdvp/unified_four_regimes
d=transition_tdvp.unified_four_regimes
shasum -a 256 -c "$D/distribution.sha256" > "$tmp/verified"
python3 -m "$d.physical"
python3 -m "$d.independent"
python3 -m "$d.audit" --physical
python3 -m pytest -q -p no:cacheprovider "$D" transition_tdvp/interacting_scaling transition_tdvp/study_b_prepared_siip
mkdir "$tmp/plot"
cp "$D/per_map.csv" "$tmp/plot/"
python3 -m "$d.figure" "$tmp/plot"
python3 "$D/check_exports.py" "$tmp/plot"
python3 -Bu -m "$d.run" "$tmp/replay"
python3 -m "$d.audit" --folder "$tmp/replay" --write
python3 -m "$d.compare" "$tmp/replay"
python3 -m "$d.figure" "$tmp/replay"
```

[The plotting script](figure.py) checks all 96 marker coordinates, thresholds, continuations and timing envelopes directly against the CSV before writing both exports. A clean export reproduced the archived PDF and PNG byte for byte from the CSV. A new 32-process measurement reproduced all 128 physical output hashes and signed distances. The [measurement logs](logs/) include CPU time and process peak RSS in MiB. RSS includes the common loaded input. Worker RSS also includes observation. The fixed wall ceiling was 360 solver seconds per layer with a 2 GiB process watchdog. All trajectories reached update four.
