"""Independent entropy and ablation checks for the comparison."""

from dataclasses import replace

from ..cmi_loss_lift import s120
from .extended import long_case
from .gaussian_study import save
from .study import EXTENDED


def audit():
    # Exact physical prefixes in the same bonds-first order as the dimer fit.
    rows = []
    for j in range(8):
        for term in s120.spin.terms(10, 0.):
            rows.extend(s120.one(10, "biased", j/8, .125, term,
                                 [(6, 6, "polar")], prefix=True))
    save("dimer_gates", rows)
    print("dimer", min(row["cmi"] for row in rows), max(row["loss"] for row in rows))


def ablate():
    rows = []
    for model, n, gamma, end in [("SWSSB", 16, "", 8.), ("S120", 10, 1., .125)]:
        variants = {"extended": EXTENDED, "cap8": replace(EXTENDED, max_cap=0),
                    "warm": replace(EXTENDED, reuse=True)}
        # Until t=.125 spin never needs a larger cap in the cold test.
        for label, cfg in variants.items():
            if label == "cap8" and model == "S120":
                continue
            if label == "warm" and model == "SWSSB":
                continue
            row, _ = long_case(model, n, gamma, cfg, label, end)
            print(model, label, row["peak"], row["bond"], flush=True)
            rows.append(row)
    save("ablation", rows)


if __name__ == "__main__":
    audit()
    ablate()
