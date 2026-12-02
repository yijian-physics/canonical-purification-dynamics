# Dense finite-chain controls for the physical tangent flow

The control starts with a physical-site tensor train for the vacuum. A single Taylor action of the Lindblad generator opens the density at $h_0$ and its principal square root initializes the smooth trajectory. Subsequent stages take the current tensors, contract $X$, form $X^2$, apply the physical generator and solve $XF+FX=\mathcal L(X^2)$ by spectral division. The only accepted state carried forward is the spatial root. These controls test the smooth equation and the time discretization at sizes where the dense ambient solve fits. [Implementation](control.py) · [Run settings and scores](results/control_summary.csv)

For a rank-capped Hermitian train we work in an orthonormal real Pauli basis. The orthogonal projector onto the span of all adjacent two-site variations is the sum of the two-site center projectors minus their neighboring one-site overlaps. Each center projector leaves its physical indices free and projects onto the prefix and suffix Schmidt spaces of the current train. The suffix QR uses the full contracted suffix at each cut. The explicit-variation test compares this implementation with a dense orthonormal basis for the entire span. We remove the radial component of the projected velocity and retract each stage by Hermitian tensor-train SVD and normalization. Saturating the chart at $4^{\lfloor N/2\rfloor}$ makes the projector the identity on the real Hermitian space. [Projector and symmetry tests](tests/test_control.py)

The guarded runs retain positive spectral denominators above a sector-relative threshold with absolute floor $10^{-25}$. For the pump they also restrict the ambient solve to the known empty-dark support. The guarded retraction removes negative eigenvalues before TT rounding. A subsequent cut can change the sign. The S120 Lawson integrator applies the exact linear dephasing map to root-stage combinations and evaluates the remaining nonlinear velocity from the stage root. The headline native methods instead solve the projected equation itself. Projecting an ambient solution and solving a projected equation generally give different velocities on a reduced chart.

## Saturated checks through time 32

Every row uses the same guarded RK4 grid, mesh parameter 0.2, relative cutoff $10^{-8}$, and separate opening at $1/1024$. Peaks use the saved time grid.

| Sites | Pump peak | Pump at 32 | S120 peak | S120 at 32 |
|---:|---:|---:|---:|---:|
| 4 | 2.28e-5 | 4.24e-10 | 7.73e-7 | 1.71e-7 |
| 6 | 5.83e-5 | 8.58e-8 | 1.25e-6 | 3.61e-7 |
| 8 | 1.09e-4 | 6.57e-7 | 1.87e-5 | 5.74e-7 |

At six sites with cap 16, mesh 0.15 and cutoff 0.001, pump and spin sampled peaks were 0.00391 and 0.265. Reducing the mesh to 0.0375 gave 0.00719 and 0.117 respectively. This comparison shows why timestep refinement alone is insufficient evidence for convergence at fixed cap and cutoff. The ten-site dense pump control reached 0.115 of its requested 8, and the ten-site symmetric spin control reached 2.4 of 8. Both are marked with their wall-time censor in the released table. Across the full control grid, 63 of 67 attempts reached the requested endpoint.

Run the main controls from the repository root with one BLAS thread per worker.

~~~sh
python3 -m transition_tdvp.vacuum_spatial_tdvp.control_grid size mesh cap diffusion projector_controls --workers 2
python3 -m transition_tdvp.vacuum_spatial_tdvp.overview
~~~

Individual files also record the pilot settings, actual accumulated steps, time spent evolving and scoring, observed negative-part norm and projection/truncation diagnostics. The dense controls have exponential memory requirements. [Per-attempt records](results/control) · [Runner for individual cases](control_run.py)
