# Independent transfer replays

## Plan frozen before candidate validation

Use the original [manifest](../adaptive_spatial_siip/transfer_data/cases.json) on the
reviewed baseline `33327cc9c4e3f408e7463afcfb8513d8debcef3d` and on one candidate.
Both receive the original 180 s for each six-site call, 45 s for larger calls and 75 s
for long larger calls. The solver polls elapsed time on its inner loop. Input
preparation and conversion, support opening and generator formation are charged to total
runtime outside these solver deadlines. Both sides use single-threaded double-precision
kernels in a fresh process for each trajectory, with a 2048 MiB process high-water
guard polled at action boundaries. Record observation times and process peaks after
observation separately. The original source guard is six million complex elements.
The candidate uses the same 96,000,000-byte ceiling on the leading long-chain source
intermediate. Save all accepted physical endpoints as signed scores and tensor digests.

Only for a **timeout** on either side among the six direct and nine previously passing
larger transfers (indices 1, 3, 5, 6, 7, 8, 9, 10, 12), repeat the affected comparison
from scratch at twice the wall limit on both sides. Retain both original-budget records.
This rule accommodates machine load near a deadline. Neither memory stops nor accuracy
failures qualify. All these runs are single-run scaling probes.

## Additional baseline reproduction

The two pump rows whose baseline deadline expired before the expected workspace stop
(scale 17 and 21) also receive matched double-budget replays. This extension was selected
after the fresh baseline matrix to identify the limiting resource. The primary results
and the comparison at the original budgets remain separate.

## Outcomes at original budgets

The candidate passed all six direct transfers and **11 of 22** larger transfers.
The reviewed nine successes all passed. The two additional cases are the 16-site
periodic seeded and edges preparations. The [primary data](transfer_data/comparison.csv)
contain every row, including failures. Each reported error covers the independently
verified prefix only. The times in the two outcome columns are physical times of the
last scored state, with the limiting resource indicated. The three rightmost columns
describe the candidate.

| Grid | Family | N | Input | To | Base | Candidate | Peak upper | Seconds | MiB |
|---|---|---:|---|---:|---|---|---:|---:|---:|
| D0 | SWSSB | 6 | seeded | 1 | pass | pass | 0.0004250 | 1.01 | 69.5 |
| D1 | SWSSB | 6 | pair | 1 | pass | pass | 0.0014260 | 2.85 | 69.5 |
| D2 | S120 | 6 | biased | 1 | pass | pass | 0.0000961 | 0.49 | 70.2 |
| D3 | S120 | 6 | pair | 1 | pass | pass | 0.0000588 | 0.35 | 67.1 |
| D4 | pump | 6 | vacuum | 0.5 | pass | pass | 0.0010247 | 5.48 | 76.2 |
| D5 | pump | 6 | thermal 1 | 1.5 | pass | pass | 0.0003841 | 1.59 | 68.0 |
| S0 | SWSSB | 16 | seeded | 1 | source at 0.33333 | pass | 0.0008209 | 19.03 | 535.0 |
| S1 | SWSSB | 16 | pair | 1 | pass | pass | 0.0024976 | 10.31 | 218.2 |
| S2 | SWSSB | 16 | edges | 1 | source at 0.5 | pass | 0.0008150 | 12.27 | 471.2 |
| S3 | SWSSB | 16 | iid | 1 | pass | pass | 0.0008158 | 2.94 | 133.0 |
| S4 | SWSSB | 16 | seeded | 8 | source at 0.33333 | time at 2 | 0.0008209 | 75.03 | 1098.9 |
| S5 | S120 | 8 | biased | 1 | pass | pass | 0.0001071 | 2.59 | 78.3 |
| S6 | S120 | 8 | pair | 1 | pass | pass | 0.0000588 | 1.03 | 73.6 |
| S7 | S120 | 8 | polarized | 1 | time at 0.225 | pass | 0.0031480 | 43.86 | 147.1 |
| S8 | S120 | 8 | fair | 1 | pass | pass | 0.0001068 | 1.51 | 78.7 |
| S9 | S120 | 10 | biased | 1 | pass | pass | 0.0001199 | 2.60 | 116.3 |
| S10 | S120 | 10 | pair | 1 | pass | pass | 0.0000588 | 0.44 | 66.8 |
| S11 | S120 | 10 | polarized | 1 | source at 0.01 | action at 0.01 | 0.0074176 | 6.21 | 198.7 |
| S12 | S120 | 10 | fair | 1 | pass | pass | 0.0001191 | 1.05 | 80.0 |
| S13 | S120 | 10 | polarized, γ=0 | 8 | source at 0.01 | action at 0.01 | 0.0074176 | 6.17 | 196.8 |
| S14 | S120 | 10 | polarized, γ=1 | 8 | source at 0.01 | action at 0.01 | 0.0002404 | 29.22 | 499.6 |
| S15 | pump | 16 | thermal 4 | 4.5 | source at 4 | action at 4 | 0.0056539 | 10.61 | 196.5 |
| S16 | pump | 16 | thermal 4 (repeat) | 4.5 | source at 4 | action at 4 | 0.0056539 | 10.60 | 202.0 |
| S17 | pump | 32 | thermal 4 | 4.5 | time at 4 | time at 4 | 0.0065868 | 46.34 | 530.1 |
| S18 | pump | 64 | thermal 4 | 4.5 | source at 4 | time at 4 | 0.0068484 | 46.84 | 1485.8 |
| S19 | pump | 16 | thermal 1 | 1.5 | source at 1 | action at 1 | 0.0021935 | 9.26 | 223.0 |
| S20 | pump | 16 | detuned | 1.5 | source at 1 | time at 1 | 0.0000097 | 46.02 | 771.6 |
| S21 | pump | 16 | pair | 0.5 | time at 0.025165 | time at 0.025165 | 0.0001438 | 45.22 | 425.0 |

S15 and S16 have identical input and generator hashes. The legacy width labels give
six distinct larger pump cases across seven trials. None passed. Six sites still pass
for both pump inputs, but several small workloads have higher wall times with the
candidate. These single observations do not support a speedup claim.

**What changed on the ring.** All 26 forces on each of S0 and S2 used the
automatically detected commuting subspace. Each run also checked the rounded
velocity twice with a full sweep. Peak active and full dimensions were 18,666 and
121,196 on S0, and 15,592 and 100,696 on S2. The nominal direct-sum ranks of 468
and 416 fell to measured work ranks of 350 and 313. Stored bonds reached 39 and 35.
Both stored bonds fit the unchanged cap of 80. S4 reached 2 of 8.

**Remaining costs.** The eight-site polarized run passed with 33 tolerance misses in
106 completed forces. All three larger polarized trials reached the spatial action
guard before accepting any step past the opening. On the 64-site pump the old policy
stopped before the first source. The new source completed in 14.02 s, using 670
slices with 99 suffix recomputations. It scheduled 5,997,089 complex elements at
peak. Six actions then took 31.11 s and the solver expired without advancing time.
The estimated sweep cache alone was 1.19 GB. The source improvement did not resolve
the cost of repeated Sylvester actions.

**Reading the files.** D and S identify direct and scale entries in the original
manifest. The [baseline](transfer_data/base) and [candidate](transfer_data/candidate)
traces include supplied-input scores, per-cut ranks, signed distances and margins.
The candidate's force details include rejected stages. The action counter includes
probe actions and work on interrupted solves. Force and solve totals count only
completed calls. The entry `scratch_bytes` includes prospective demand for the
rejected allocation on an action guard stop. The 96 MB ceiling concerns the leading
intermediate. Simultaneous buffers and environments require additional storage.
For S0 and S2 the estimated local source live bounds were 156.3 and 105.8 MB.
Use `rss_mib` for measured process high water through the solver and
`observer_rss_mib` for the cumulative peak through observation. Stage counters
can overlap. Input conversions and solver calls contribute to `total_s`.
Observation runs separately and the tiny six-site conversion check precedes
evolution, so the six-site solver high water includes that check.

## Matched secondary runs

The fresh baseline at primary budgets passed eight larger rows, encountered eleven
source guards and timed out three times. With just those three comparisons repeated
at 90 s per solver, the [secondary checks](transfer_data/twice/comparison.csv)
recover the reviewed split of nine passes and thirteen source stops.

| Grid | Base at 90 s | Candidate at 90 s | Last verified physical time on both |
|---|---|---|---:|
| S7 | pass, 64.28 s | pass, 56.03 s | 1 |
| S17 | source stop, 73.01 s | action stop, 85.60 s | 4 |
| S21 | source stop, 73.24 s | timeout, 90.83 s | 0.025165 |

S7 had the same peak upper bound of 0.003148 on both methods. Each used 106
completed forces and missed the inner tolerance 33 times. Work rank fell from
720 to 400 at stored rank 80, with measured high water of 230.0 and 125.2 MiB.
S17 and S21 made no additional verified progress with the longer budget.

## Reproduce the transfer matrix

Run from a checkout of this study. Set `BASE_DIR` to a clean checkout of the reviewed
commit with no local changes. The script checks the commit and worktree, imports from
that checkout for the baseline and from the study checkout for the candidate. Choose a
new `OUT`. Existing trajectory files will be refused.

```sh
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=transition_tdvp/scaling_adaptive_siip
OUT="$(mktemp -d)"
python3 "$D/transfer.py" base --checkout "$BASE_DIR" --out "$OUT"
python3 "$D/transfer.py" candidate --out "$OUT"
python3 -m transition_tdvp.scaling_adaptive_siip.transfer_audit --out "$OUT" --primary-only
python3 - "$OUT/comparison.csv" <<'PYTHON' > "$OUT/repeat.txt"
import csv, sys
with open(sys.argv[1]) as f:
    trials = {(r["group"],r["id"]) for r in csv.DictReader(f)
              if r["status"] == "budget" and
              (r["reviewed_pass"] == "True" or r["method"] == "base")}
for group, i in sorted(trials):
    print(group, i)
PYTHON
while read -r group i
do
  python3 "$D/transfer_repeat.py" base --checkout "$BASE_DIR" --out "$OUT" --group "$group" --index "$i"
  python3 "$D/transfer_repeat.py" candidate --out "$OUT" --group "$group" --index "$i"
done < "$OUT/repeat.txt"
python3 -m transition_tdvp.scaling_adaptive_siip.transfer_audit --out "$OUT" --rescore-inputs
```

To audit the distributed results use the final command without `--out "$OUT"`. The
audit also validates every imported repository source against the working tree or
base Git object, checks the paired physical inputs and generators byte-for-byte,
and independently recomputes the signed pass criterion from each scored endpoint
and reference radius. The optional input rescoring reruns the supplied input
observers. No results archive is read by an evolution.
