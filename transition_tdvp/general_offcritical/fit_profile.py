"""Compare equivalent jump-operator fits on numerical roots from the prior study."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..pump_scaling.resume import load_root
from .pump_signed import fit_jump_rotations
from .word_gram import WordFit


def main():
    root = Path(__file__).parent
    rows = []
    for path in (
        "cap24_n16_g1_t1.0.npz",
        "cap24_n32_g1_t1.0.npz",
        "pruned_n64_g1_t1.0.npz",
    ):
        t, x = load_root(root.parent / "pump_scaling/results" / path)
        m = x.n
        words = np.tile(np.eye(2), (m, m, 1, 1))
        for j in range(m):
            words[j, :j] = np.diag([1.0, -1.0])
            words[j, j] = [[0.0, 0.0], [1.0, 0.0]]
        channels = []
        for j in range(m):
            for k in (1, 2):
                if j + k <= m:
                    w = np.zeros(m)
                    w[j : j + k] = 1.0
                    channels.append((w, range(max(0, j - 4), min(m, j + k + 4))))
        tick = perf_counter()
        plan = WordFit(words, channels)
        build = perf_counter() - tick
        times = []
        for i in range(3):
            tick = perf_counter()
            new = plan.coefficients(x)
            times.append(perf_counter() - tick)
        # The dense all-pairs routine allocates several m² x chi² complex
        # environments. Pair it at 16/32 and profile the compiled route at 64.
        oldtime = delta = None
        if m <= 32:
            tick = perf_counter()
            old = fit_jump_rotations(x, words, channels)
            oldtime = perf_counter() - tick
            delta = float(np.linalg.norm(old - new) / np.linalg.norm(old))
            assert delta < 1e-9
        rows.append(
            dict(
                input=path,
                n=m,
                t=t,
                radius=4,
                root_bond=x.bond_dimension(),
                compile_seconds=build,
                unique_transfers=len(plan.nodes),
                compiled_seconds=float(np.median(times)),
                dense_seconds=oldtime,
                relative_difference=delta,
            )
        )
    (root / "results/fit_profile.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
