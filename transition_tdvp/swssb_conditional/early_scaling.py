"""Collect signed scores for the changing large-ring early-time tests.

Both scored positive-root references are independently evolved population trains.
The empirical margin combines per-clock sampling and refinement sensitivity.
A positive margin to the accuracy target applies only to these reference checks.
"""

import csv
import json

from .study import OUT


def read(path):
    return json.loads(path.read_text())


def report():
    summaries = []
    for n, r, cap, dt in [
        (64, 3, 16, 0.25),
        (128, 3, 16, 0.25),
        (256, 3, 16, 0.25),
        (256, 4, 20, 0.125),
    ]:
        name = f"early-n{n}-a005-r{r}c{cap}"
        layout = "moving" if r == 3 else "contracted"
        lift = read(
            OUT
            / f"scaling_n{n}_a0.05_uniform_b{r}_c{cap}_h{dt:g}_t1_{layout}_every.json"
        )
        journals = []
        journal_names = []
        for c, h in ((24, 0.03125), (32, 0.015625)):
            files = list(OUT.glob(f"scaling_reference_{name}_c{c}_h{h:g}_t1*.json"))
            if len(files) != 1:
                raise ValueError(
                    f"expected exactly one population reference for {name} and cap {c}"
                )
            journals.append(read(files[0]))
            journal_names.append(files[0].name)
        coarse, fine = journals
        ref_change = read(
            OUT
            / f"scaling_score_{coarse['population_cache']}_{fine['population_cache']}.json"
        )
        times = [x["t"] for x in lift["rows"]]
        if any(
            [x["t"] for x in obs["rows"]] != times for obs in (coarse, fine, ref_change)
        ):
            raise ValueError(f"incomplete reference scores for {name}")
        if times[-1] != 1:
            raise ValueError("early-time trajectory incomplete")
        peak = max(fine["rows"], key=lambda r: r["estimate"])
        # A measured discrepancy between refinements is a sensitivity indicator,
        # not a proven error bound on the continuum target.
        margin = [
            max(a["two_se_upper"], b["two_se_upper"]) + s["two_se_upper"]
            for a, b, s in zip(coarse["rows"], fine["rows"], ref_change["rows"])
        ]

        def last_below(tolerance):
            good = None
            for t, m in zip(times, margin):
                if m > tolerance:
                    break
                good = t
            return good

        summaries.append(
            dict(
                n=n,
                prep=lift["prep"],
                alpha=lift["alpha"],
                radius=r,
                cap=cap,
                dt=dt,
                layout=layout,
                time=times[-1],
                steps=len(times) - 1,
                coarse_peak=max(x["estimate"] for x in coarse["rows"]),
                fine_peak=peak["estimate"],
                fine_peak_time=peak["t"],
                fine_peak_two_se_lo=peak["two_se_lower"],
                fine_peak_two_se_hi=peak["two_se_upper"],
                peak_reference_change=max(x["estimate"] for x in ref_change["rows"]),
                largest_margin=max(margin),
                supported_through_at_1pct=last_below(0.01),
                supported_through_at_0_1pct=last_below(0.001),
                cpu_s=lift["cpu_s"],
                wall_s=lift["seconds"],
                process_rss_mib=lift["process_rss_mib"],
                clipped_conditionals=sum(
                    x["material_clipped_conditionals"]
                    for j in (coarse, fine, ref_change)
                    for x in j["rows"]
                ),
                zero_prefixes=sum(
                    x["zero_prefixes"]
                    for j in (coarse, fine, ref_change)
                    for x in j["rows"]
                ),
                profile=name,
                coarse_observer=journal_names[0],
                fine_observer=journal_names[1],
                reference_change_observer=f"scaling_score_{coarse['population_cache']}_{fine['population_cache']}.json",
            )
        )
    with (OUT / "early_signed.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(summaries)


if __name__ == "__main__":
    report()
