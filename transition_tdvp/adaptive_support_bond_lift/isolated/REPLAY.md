# Replaying isolated Test A

Use the repository root containing `transition_tdvp`, Python 3.9, NumPy 2.0, SciPy 1.13 and Matplotlib. The original campaign used double precision on Apple silicon. The digests are bitwise checks. LAPACK and SVD gauge differences on another platform can break them even at comparable errors. Keep Python assertions enabled.

## Archived evidence

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
D=transition_tdvp/adaptive_support_bond_lift/isolated
d=transition_tdvp.adaptive_support_bond_lift.isolated
shasum -a 256 -c "$D/sources.sha256"
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.figure"
```

The audit consumes every row of [calls.jsonl.gz](calls.jsonl.gz). It reconstructs the [score table](scores.csv.gz) and [summary](summary.json), checks published and fresh input digests, recomputes decisions from every signed-distance trace, verifies local supports and queried unions, and checks defect, rank, displacement and cost accounting. It compares the published current lift's endpoints and verifies code hashes. Full dynamical regeneration is separate.

## Fresh runs

Use an empty temporary directory. The baseline jobs reproduced the publication comparators before adaptive validation. The next workers loaded those immutable baseline results, regenerated each submitted input, then ran the new arms. Only after freeze did those workers generate any of the 72 new inputs and their comparators. Each process sets a 2048 MiB watchdog and each job writes an atomic per-input record. Baselines used four workers, validation two. Parallel workers contend with other runs, so elapsed cost comparisons use the parent study's paired fresh-process test. The additional offline profile records come from digest-checked copies and contain no solver results.

```bash
out=$(mktemp -d)
export MPLCONFIGDIR="$out/mpl" XDG_CACHE_HOME="$out/cache"
for i in 0 1 2 3; do
  python3 -Bu -m "$d.baseline" "$out" "$i" 4 >"$out/base$i.log" 2>&1 &
done
wait
for i in 0 1; do
  python3 -Bu -m "$d.campaign" "$out" "$i" 2 >"$out/new$i.log" 2>&1 &
done
wait
python3 -Bu -m "$d.exterior" "$out"
```

Run the following only in a working copy prepared for regenerating the archived results. It replaces the compressed records, score table, summary and figure there. Keep first attempts for budget comparisons.

```bash
python3 -m "$d.audit" --pack "$out"
python3 -m "$d.audit"
python3 -m "$d.figure"
```

## Record conventions

- Each row represents one input, indexed in [campaign order](campaign.py). `calls` holds new current and ranked measurements. `methods` holds joint and the declared controls. The `68` alias at seven sites uses the single charged `66` call. The score table counts executions only. The `large` summary uses the alias to make paired fixed-policy comparisons.
- Row fields `prep`, `new_prep`, `observer`, `new_observer` and `profile.seconds` are independent work in seconds. Solver `seconds` includes initialization and all retries. `rss` is the process high-water mark in MiB. `watchdog` and the 1 GiB scratch screen are separate limits.
- `windows` is indexed by gate width. Each width has a unique centered start on this panel. `ci` and `co` are the incoming and outgoing CMI in nats. `L` is their difference. `d` is the exact offline optimum. Access these fields with each trial's `w`, including rejected trials. `queries` retains every attempted fit and its support. `r` in the accepted record is the union, while `chosen_r` is the accepted fitting width.
- `trace` consists of physical exposure and raw signed-root distance pairs. The guarded `peak` in the score table includes the row's `margin`, counted once. `last` is the distance at the last accepted exposure. `first` is the first observed threshold miss, if any. Time and solver stops fail independently of the last distance.
- For a lift, `pre` uses the exact input, `numerical` the submitted input before cutting, and `post` the normalized split output. All three compare to the same positive reference root. `displacement` includes normalization. Every isolated lift has one physical operation and starts without feedback. The only carried error comes from conversion of its input.
- `profile` records bonds before and after moving the center on an independent input copy. `inherited` in the score table is the largest unmodified exterior bond, `split` the largest new internal bond, `stored` the largest output bond, `maximum` the peak stored bond and `work` the full temporary split rank. The soft local ceilings apply only to new splits. `pass_output` and `pass_both` additionally require the arm's hard ceiling on the output or on both input and output. `pass_strict32` applies a common whole-state ceiling of 32 at both ends.
- For single chains `spectra` holds every cut of the exact input and target. `min01` is the number of singular vectors needed for an unguarded 1% tail. `tails` lists discarded Frobenius norms at ranks 32, 48, 64, 80 and 128. For joins the inherited observer uses its separate radius and conversion guard. An isometric QR of stacked exact and submitted half-chain columns permits streaming the pre-cut errors without constructing the full joined matrix.
