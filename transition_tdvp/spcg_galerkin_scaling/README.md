# Root-only TDVP across mixed-state transitions

Start with the [research report](REPORT.md) for the physics, force equations, validation tiers and measured limits. The study compares the repository’s product-preconditioned ambient Sylvester solve with unpreconditioned and preconditioned Galerkin solves on a common two-site tangent space. Every production arm constructs the density from its current root.

| Question | Code and results |
|---|---|
| Which force is being approximated? | [Occupied tangent coordinates](charge_frame.py), [projected solvers](projected_solver.py), [exact frozen comparisons](frozen_solvers.md), [matched accuracy table](results/matched_force_accuracy.csv) |
| How do trajectories differ? | [Matched stage provider](stage.py), [dense-validation driver](general.py), [endpoint and failure table](results/general_endpoints.csv), [sampled coherent bond thresholds](results/coherent_thresholds.csv) |
| How do sizes and rates affect the ring? | [Periodic-ring study](ring_study.md), [thresholds](results/ring/bonds.csv), [matched force and reset data](results/ring) |
| Which parts run without dense export? | [Tensor evolution](tensor_evolution.py), [charge-preserving storage](tensor_charge.py), [independent reference contractions](tensor_reference.py), [tensor study and certificates](tensor_tier.md), [smooth trajectory audits](results/tensor) |
| How are coherent roots scored? | [Gaussian and commuting-channel observers](coherent_reference.py), [reference-only Schmidt data](results/coherent_reference.jsonl.gz), [symmetry and compression](results/coherent_representation.jsonl), [reset and perturbation controls](results/coherent_resets.jsonl) |
| How do I reproduce a result? | [Commands and resource notes](reproduce.md), [run manifest](results/manifest.jsonl), [earlier-target replay](results/baseline_checks.json) |

The ambient method is S-PCG. S-II uses unpreconditioned LSMR, and S-II-P requests projected product PCG with a recorded minimum-norm fallback on unresolved or signed ranges. E-A and E-II are validation controls. Diagonal-ring tables use A-PCG, G-LSMR, G-P, E-A and E-G for the corresponding comparison arms. G-P uses the projected inverse diagonal of the ambient multiplication operator. See the ring supplement for the additional identity-CG and product-metric controls and the meaning of each label in its raw files.
