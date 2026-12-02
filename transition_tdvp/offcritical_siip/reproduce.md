# Running and checking the off-critical study

The study starts at commit `dfbaa9dcab5ec64a226737f98b17acf9c6e225b7` of the published physical-site S-II-P branch. On this branch all three original physical models, the earlier research archive and their source implementations remain available. The new package contains its deformed models, experiments, verification and plots. The benchmark host was an eight-core Apple M2 with 8 GiB of RAM. One BLAS thread ran per worker. Independent jobs shared this machine; measured seconds and time-budget censoring depend on load. [Environment](results/environment.json)

## Execute individual solver tests

From the repository root with its scientific Python environment, these commands run a group at the requested ring rates and selected coherent trajectories from their pure initial states. A ring group reuses a historical journal only when its entire numerical configuration matches. Each high-cost run specifies its own budgets. Use a fresh checkout for reruns that write results if you need to preserve the published measurements.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.offcritical_siip
python3 -m "$m.ring_study" budget
python3 -m "$m.pump_study" gate4 gate6 gate8 gateprecise_12
python3 -m "$m.spin_study" resolved_n6_g1_m0.85 resolved_n10_g1_m1.45
python3 -m "$m.spin_guard" long8_m0.85
~~~

The case dictionaries and model-specific run instructions give the rates, generator normalization, clocks, mesh, rank budgets, guard and scorer budgets, and finite-size controls. Each accepted record starts from or continues the numerical root. The ring journals include the original archived source for the reused cases, and the large-ring count check records its family error probability, draw count and seed. [Ring](ring.md) · [Pump](pump.md) · [S120](spin.md)

## Independent references and analysis

The reference studies use the exact gain covariance on the open pump, the bulk Toeplitz kernel, and the S120 interval Schur kernel. They do not run the TDVP solver. The equal-activity study labels unmatched finite pump fillings explicitly when a dark original chain cannot attain them. The numerical quadrature's error estimate excludes floating-point and Toeplitz-recursion errors. The analysis combines the frozen model journals and produces the figures and target table.

~~~sh
python3 -m "$m.reference_study"
python3 -m "$m.gaussian_cmi"
python3 -m "$m.activity_control"
python3 -m "$m.comparison"
python3 -m "$m.figures"
~~~

In the target table a pass requires a completed horizon and an upper bound or independent observation at **every** accepted endpoint. A measured lower bound at any sampled time is sufficient for a miss at the corresponding target. Censored prefixes and checkpoint-only passes carry no full-path success credit. A guarded path includes the opening and charges its verification costs. An independent after-the-fact scorer can also establish that every accepted root passed. The least measured total time includes offline scoring; the separately selected least online time covers only the physical solver and the acceptance gate. At wall limits an unfinished unjournaled proposal may add further time. [Target table](results/accuracy_targets.csv) · [Input paths](results/trajectory_comparison.csv)

## Verification

The model verifiers reconcile the numerical journals, saved tensors, rank and error records. The integrated verifier checks the published cost/target table against those journals, matches both independent pump CMI computations, replays three spatial rank profiles and checks equal physical activities and bounds. The archived verification covers 164 connected experiments, including 29 reused ring journals with matched configurations. Of these, 151 reached their requested horizon irrespective of accuracy. All 28 focused tests passed. The repository regression passed 498 tests including the focused collection, and four executable benchmarks. [Integrated receipt](results/verification.json) · [Focused tests](results/test.txt) · [Repository regression](results/regression.txt)

~~~sh
python3 -m "$m.ring_verify"
python3 -m "$m.pump_verify"
python3 -m "$m.spin_verify"
python3 -m "$m.verify"
python3 -m pytest -q transition_tdvp/offcritical_siip
python3 -m transition_tdvp.adaptive_stabilized.regression
~~~

Before rerunning studies that write results, verify the byte-for-byte archive from `transition_tdvp/offcritical_siip` with `shasum -a 256 --check --quiet results/SHA256SUMS`. [Checksum list](results/SHA256SUMS)
