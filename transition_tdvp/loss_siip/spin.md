# S120 controls for the projected Sylvester benchmark

The S120 channel includes each nearest-neighbor jump and both boundary
jumps, with extra onsite rate zero. We compare the signed Frobenius
distance to the principal square root of the full state. The observer
applies the independent commuting Schur channel and diagonalizes its
output at each checkpoint. Errors include the initial tensor-train
compression. No output of the observer enters a force or a time step.

## Initial states and small-loss controls

Write $X,Z$ for Pauli matrices **in the jump eigenbasis**. Averaging
over the physical dimer preparation in the
[local-lift benchmark](../cmi_loss_lift/s120.md) gives

$$
 \rho_0 = 2^{-N}(I+b Z^{\otimes N})
            \prod_{j=0}^{N/2-1}(I+\tfrac14 X_{2j} X_{2j+1}).
$$

Here $b=1/2$ for the biased preparation and $b=0$ for the fair one.
The factors commute. For any Hermitian involution $P$,

$$
 \sqrt{I+cP}=\cos(\theta)I+\sin(\theta)P,
 \qquad \theta=\tfrac12\arcsin c.
$$

Multiplying these roots gives an ordinary tensor train of bond at
most four for the biased input and two for the fair one. The simulation
retains only the physical root. It has no preparation register, charge
labels or symmetry restrictions. The tests compare both inputs to the
independent dense preparation and principal square root.

In the [eight-site gate data](../cmi_loss_lift/results/s120_channels.csv)
the biased preparation has CMI at least 0.130812 nats on all 72
width-six gates. Both preparations lose at most
$9.79\times 10^{-6}$ nats per gate. The [polarized continuation](../cmi_loss_lift/results/opening_gates.csv)
starts from the supplied principal root at $t=0.01$. At width six its
largest loss is 0.000132 nats over 11 gates ending at $t=0.02$. This
short control omits the initial opening from the pure state.

## Legacy S-II-P and lift costs

The [existing S-II-P control](results/spin_baseline.csv) uses the
two-site Hermitian tangent, the three-rail generator MPO and the shared
matrix-free MINRES solve in `compact_siip`. The stored root cap is 6,
the force cap 12 and the root truncation tolerance 0.00015. The
Bogacki–Shampine integrator uses a fixed grid and reuses its endpoint
force. Dimer runs use Lawson transport, 8 steps of 0.125, and up to
8 MINRES iterations at relative tolerance $10^{-4}$. The polarized
continuation takes one ordinary step of 0.01 with up to 32 iterations
at $10^{-6}$. The iteration cap can terminate an inexact solve.
The [new shared integrator](results/comparison.csv) reports
wall time separately and scores every accepted time, including internal
steps.

The [lift controls](results/spin_lifts.csv) use cap 16, one ordered
bonds-first sweep per observation interval and the previous physical
window clocks. The active width $W$ is 4 or 6. Dimer gates use the
Schur polar fit at width $W$. The polarized and remote-pair gates use
regularized Procrustes at fitting width $W+2$. The polarized input
has initial compression errors 0.001259 for S-II-P and 0.0000415 for
the lifts. This explains why the compressed width-six lift result can
differ slightly from the previous dense application of the same gates.

Each entry gives peak checkpoint error and evolution CPU seconds in
parentheses. The timer excludes input construction and the dense observer.
These are single runs on a shared machine.

| Preparation | Legacy S-II-P | Lift W4 | Lift W6 |
|---|---:|---:|---:|
| Biased, N=8 | 0.001842 (2.888) | 0.007554 (0.103) | 0.002474 (1.724) |
| Fair, N=8 | 0.000653 (1.768) | 0.007554 (0.102) | 0.002475 (1.698) |
| Biased, N=10 | 0.002233 (5.181) | 0.009502 (0.179) | 0.003499 (2.497) |
| Fair, N=10 | 0.000720 (2.508) | 0.009502 (0.182) | 0.003500 (2.595) |
| Polarized continuation, N=10 | 0.003150 (0.133) | 0.007732 (0.042) | 0.002454 (0.335) |

The [additional polarized controls](results/spin_late.csv) cover the
same output times as the shared integrator. On the supplied
interval from 0.125 to 0.25 the largest
[per-gate losses](../cmi_loss_lift/results/opening_gates.csv) are
0.007854 and 0.002518 nats for widths four and six. The compressed lift
errors are 0.044775 and 0.011581. For the full quench we start from the
pure state, include observations at 0.01 and 0.02, and continue on the
0.125 grid up to 1. The 110-gate peak errors are 0.224094 and 0.065072.
The latter run uses 2.925 CPU seconds. These runs add two early sweeps
to the previous [88-gate benchmark](../cmi_loss_lift/results/s120_trajectories.csv).

## A large-loss control with an exact local obstruction

The extra remote-pair preparation has joint endpoint probabilities
$(0.45,0.05,0.05,0.45)$ in the original computational basis and
independent uniform interior bits. It is full rank. In the jump eigenbasis
the state at equal clocks is

$$
 \rho(t)=2^{-N}(I+c(t)X_0X_{N-1}),\qquad c(t)=0.8e^{-8t}.
$$

Only four jumps touch the endpoints. Each multiplies $c$ by
$e^{-2h}$ for a duration $h$. A proper contiguous window containing
one endpoint has a maximally mixed marginal. When the jump support
contains that endpoint, the CMI with its exterior given the buffer is

$$
 I(c)=\tfrac12[(1+c)\log(1+c)+(1-c)\log(1-c)].
$$

For the first bond jump at $h=0.125$, $c'=0.8e^{-0.25}$.
The CMI falls from 0.368064 to 0.209136 nats, a loss of 0.158928.
An interior jump disjoint from both endpoints has zero CMI and zero loss.

The normalized root has two Schmidt coefficients
$(\cos\theta,\sin\theta)$ across the active window and exterior,
with orthogonal exterior factors proportional to the identity and the
remote Pauli. A unitary on the window leaves the exterior unchanged.
Its overlap with the target is at most
$\cos\theta\cos\theta'+\sin\theta\sin\theta'$, attained by the
identity. The first gate therefore has minimum signed root error
$2\sin((\theta-\theta')/2)=0.127250$ at any proper width containing
the local endpoint. The code checks both this bound and the first CMI
loss against a dense active-unitary optimization and dense entropies.

For $N=10$, the [88 ordered gates](results/spin_pair.csv) at
$W=6$ and fit width 8 all return the identity, as each fits two
identical maximally mixed marginals. Their final error is 0.459375
in 0.781 CPU seconds. The one-gate lower bound applies to every active
unitary. The trajectory error describes this particular fitting rule.
The exact physical root stays at bond two and its changing coefficients
are accessible to a global tensor-train tangent. The example separates a
local-unitary obstruction from the difficulty of a projected Sylvester
solve. It does not establish efficiency for arbitrary large-loss states.

## Reproduction

Run from the repository root.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pytest -q transition_tdvp/loss_siip/spin_test.py
python3 -m transition_tdvp.loss_siip.spin_study
```
