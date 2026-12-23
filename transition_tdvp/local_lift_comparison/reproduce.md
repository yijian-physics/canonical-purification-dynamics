# Reproduce the local-unitary comparison

Run from the repository root with NumPy and SciPy. Matplotlib draws the figure. Use one BLAS thread per process, including in timed replays.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
pkg=transition_tdvp.local_lift_comparison
python3 -m pytest -q transition_tdvp/local_lift_comparison
```

## SWSSB ring

These runs compare the original regularized fit on the same W/R and time mesh at each rate. The default contracts physical probabilities from the current amplitude. The physical-cache arm supplies exact local marginals of the split channel from a finite-ring population calculation. The `--parity` switch tests a separate parity-preserving fit. [Parameters, other window controls, and global anchors](ring.md)

```sh
for a in .15 .30 .44 .80; do
  python3 -m "$pkg.ring" --n 20 --alpha "$a"
  python3 -m "$pkg.ring" --n 20 --alpha "$a" --physical-cache
done
python3 -m "$pkg.ring" --n 10 --alpha .44 --active 9 --region 9 --cap 32 --dt .125 --parity
```

## Fermion pump

The elementary updates are finite gain channels in symmetric splitting order. Physical-cache arms specify the extra buffer surrounding each fitting region. The eight-site 6/7 examples below use strictly seven-site caches. The tagged journals include every completed step and whether a miss was already resolved by the observer’s lower bound. [Controls and separate cost replays](pump.md)

```sh
python3 -m "$pkg.pump" --n 12 --gamma 0 --active 3 --fit 4 --cap 24 --dt .25 --provider cache --buffer 1 --tag n12g0_cache
python3 -m "$pkg.pump" --n 64 --gamma 1 --active 2 --fit 3 --cap 16 --dt .5 --provider cache --buffer 1 --tag n64g1_cache
python3 -m "$pkg.pump" --n 8 --gamma 0 --active 6 --fit 7 --cap 24 --dt .25 --provider cache --buffer 0 --tag n8g0_cache67
python3 -m "$pkg.pump" --n 8 --gamma 1 --active 6 --fit 7 --cap 16 --dt .25 --provider cache --buffer 0 --tag n8g1_cache67
```

## Local Gaussian pump

The [new pump report](pump_gaussian.md) uses the same vacuum, continuous-time target and early checkpoints. Run the following from the repository root with the environment variables above. The three individual commands print timing and accuracy for one setting. The angle and channel drivers carry the frame from one interval to the next. The preparation sweep recomputes it independently at each clock. Use `--save frame.npz` to retain the terminal frame and its JSON summary and history. Use `--no-score` to omit the global observer.

```sh
pkg=transition_tdvp.local_lift_comparison
dest=transition_tdvp/local_lift_comparison/results/local_pump
python3 -m "$pkg.pump_benchmark" --method angle --n 256 --gamma 1 --width 6 --padding 2
python3 -m "$pkg.pump_benchmark" --method channel --n 256 --gamma 1 --width 16 --padding 2
python3 -m "$pkg.pump_benchmark" --method prepare --n 256 --gamma 1 --width 7
```

The following commands regenerate the complete grid, all width rejections and passes, the figure and the three MPS trajectories. They replace the corresponding local results. Timing fields depend on the host. The MPS readout tolerance of 0.001 requests a finer reference for estimating the 0.01 trajectory target.

```sh
python3 -m "$pkg.pump_benchmark" --grid "$dest"
python3 -m "$pkg.pump_widths"
python3 -m "$pkg.pump_figure"
for g in 0 1; do
  python3 -m "$pkg.pump_mps" --gamma "$g" --cap 20 --out "$dest/mps_n64_g${g}_c20.json"
done
python3 -m "$pkg.pump_mps" --gamma 1 --cap 24 --out "$dest/mps_n64_g1_c24.json"
```

The symmetric order controls extend the earlier Procrustes ledger. The default remains bonds first. The six cases below use the original time grid and regular bond cap 16. Run the comparison builder after these commands to include them.

```sh
for order in bonds-first sites-first; do
  for source in root cache; do
    python3 -m "$pkg.pump" --order "$order" --provider "$source" --active 3 --fit 5 --diagnose --tag "order_n8g1_${source}35_${order}"
  done
  python3 -m "$pkg.pump" --order "$order" --provider cache --active 4 --fit 6 --diagnose --tag "order_n8g1_cache46_${order}"
done
```

## S120

The native physical-data arm derives each local marginal from the scheduled commuting jumps. The fixed-mesh sweep below runs independently of any S-II-P journal. The matched-mesh study instead follows the accepted S-II-P times to isolate changes in the fit and gate order. Each scored run compares the actual signed amplitude to the finite-channel root. [S120 schedules and controls](spin.md)

```sh
for n in 8 10 12; do
  python3 -m "$pkg.spin" "$n" 1 5 7 4 --marginals scheduled --order sites-first --mesh fixed --max-step .5
done
python3 -m "$pkg.spin" 10 0 8 9 8 --marginals scheduled --order layers
python3 -m "$pkg.timing" 10 siip incoming/5/7 scheduled/5/7 scheduled-fixed/5/7 scheduled/6/8 incoming-fixed/5/7
python3 -m "$pkg.timing" 12 siip incoming/5/7 scheduled/5/7 scheduled-fixed/5/7 scheduled/7/8 incoming-fixed/5/7
```

## Compare results

The table builder matches model, system size and physical rate to the measured optimized S-II-P journal. It verifies chronological observations, physical checkpoints and the reported peak. It records both methods’ individual sampled peaks, both peaks restricted to common clocks, final signed errors, first resolved miss, gate or action counts, and the available timing and memory scopes. A short control retains its actual reached time. Additional small-system S-II-P comparisons use the published production profile.

```sh
python3 -m "$pkg.siip" spin 8 1
python3 -m "$pkg.compare"
python3 -m "$pkg.figure"
python3 -m transition_tdvp.adaptive_stabilized.regression
```

The `pump_cost` directory contains fresh-process controls without an observer. For ordinary pump accuracy runs, the process high-water mark includes scoring. For the ring and S120, the evolution and post-scoring high-water marks are separate. Timings for unsuccessful profiles are retained for diagnosis. [Paired trajectories](results/comparison.csv) · [Optimized S-II-P benchmarks and commands](../compact_siip/reproduce.md)

The ledger contains 55 ring, 50 pump and 93 S120 trajectories. All but one reach time 8. The eight-site ring control ending at time 0.5 is labeled in the table. The original and extracted Procrustes fit gave identical actions on the four sampled gate widths in the [native arithmetic check](results/native_equivalence.json). The [original regression log](results/regression.txt) records 640 passing tests and four executable checks. The [Gaussian pump update](results/local_pump/regression.txt) passed 732 tests and the same four executable checks.

Verify the archived files from the repository root.

```sh
(cd transition_tdvp/local_lift_comparison && shasum -a 256 -c results/SHA256SUMS)
```
