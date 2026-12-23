"""Plot both methods on matched finite chains in each regime."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .compare import HERE, OUT, baseline, read, scores, siip_file, TARGET


def main():
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharey=True, layout="constrained")
    for col, model in enumerate(("ring", "pump", "spin")):
        for i in range(2):
            if model == "ring":
                n, rate, w, r = 10, (0.44, 0.15)[i], 3, 5
                stem = f"ring_n10_a{rate:g}_w3_r5_c20_dt0.25_native"
                paths = [stem + "_t8.json.gz", stem + "_cache_t8.json.gz"]
                label = f"SWSSB, α={rate:g}"
            elif model == "pump":
                n, rate, w, r = 8, i, 3, 5
                paths = [f"pump_n8g{i}_w3.json", f"pump_n8g{i}_cache.json"]
                label = f"Fermion pump, γ={rate}"
            else:
                n, rate, w, r = 10, i, 5, 7
                order = "_sites-first" if i else ""
                paths = [
                    f"spin_n10_g{i}_w5_r7_c{4 if i else 8}_{src}_s1_h8_t8{order}.json.gz"
                    for src in ("incoming", "scheduled")
                ]
                label = f"S120, γ={rate}"
            ax = axes[i, col]
            for a, color, ls in zip(
                [
                    baseline(siip_file(model, n, rate))[2],
                    *[scores(read(OUT / p)) for p in paths],
                ],
                ("#235f8c", "#bc6532", "#287d5d"),
                ("-", "--", "-"),
            ):
                a = a[(a[:, 0] > 0) & (a[:, 2] > 0)]
                ax.plot(a[:, 0], a[:, 2], color=color, ls=ls, lw=1.75)
            ax.axhline(TARGET, color="#555555", lw=1, ls=":")
            ax.set(
                xscale="log",
                yscale="log",
                title=f"{label}   ·   N={n}, W/R={w}/{r}",
                ylim=(1e-7, 2.5),
            )
            ax.grid(alpha=0.18)
            if i == 1:
                ax.set_xlabel("Physical time")
            if col == 0:
                ax.set_ylabel("Global signed-root error")
    labels = (
        "Optimized S-II-P",
        "Lift from incoming amplitude",
        "Lift from physical channel data",
        "1% target",
    )
    handles = [
        Line2D([], [], color=c, ls=s, lw=1.8)
        for c, s in zip(
            ("#235f8c", "#bc6532", "#287d5d", "#555555"), ("-", "--", "-", ":")
        )
    ]
    fig.legend(
        handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9
    )
    fig.savefig(HERE / "trajectories.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
