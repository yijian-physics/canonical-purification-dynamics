# Spatial support and the cost of 1% purification accuracy

**Small CMI loss per map did not guarantee a fast, accurate trajectory.** The adaptive lift was much faster on the original weak-bath examples, where omitting all baths already met 1%. On the nine-spin, 75-sweep test the bath mattered. The lift missed at both couplings. Published S-II-P missed at zero coupling and stopped early at the interacting coupling.

Under repeated strong loss, S-II-P passed five sweeps up to 47 spins at zero coupling and 11 spins at interacting preparation. The six-site lift missed at the second bath. The exact-input support required at zero coupling rose from a first-sweep plateau of ten sites to eleven under driving.

- Read the [report](REPORT.md) and [methods](METHODS.md).
- View the [five-page vector PDF](figures/comparison.pdf) or the [support](figures/page-1.png), [cost](figures/page-2.png), [four regimes](figures/page-3.png), [long drives](figures/page-4.png) and [split controls](figures/page-5.png) panels.
- Inspect [matched costs](data/pairs.csv), [run summaries](data/summary.csv), [every solver event](data/events.csv.gz), [loss counts](data/layers.csv) and the [full archive](data/).
- Follow the [reproduction guide](REPRODUCE.md). From the repository root, verify the archive with `bash transition_tdvp/adaptive_bond_scaling/reproduce.sh check`.

The [11-spin checkpoint](../adaptive_drive/README.md) and [original noncommuting study](../noncommuting_drive/README.md) are unchanged.
