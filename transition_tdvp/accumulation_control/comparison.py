"""Join measured paths, resource stops and separate test populations for the report."""

from statistics import median
from .design import ARMS, DEV, RETEST, JOBS, OUT, SERIAL, raw, read
from .economy import NEW
from .control_audit import table
from .tables import write


def population(k):
    if k in NEW:
        return "additional"
    if k in DEV:
        return "development"
    if k.startswith(("mixed", "shuffle")):
        return "transfer"
    return "comparison"


def results():
    joint = {}
    for source, stop in [("summary", "completion"), ("economy", "economy_completion")]:
        ends = {(s["run"], s["method"]): s for s in table(OUT / (stop + ".csv"))}
        for s in table(OUT / (source + ".csv")):
            name, m = s["run"], s["method"]
            e = ends[name, m]
            k = s.get("parent", name)
            if s["tag"] == "seed":
                m = "seed"
            assert (k, m) not in joint
            joint[k, m] = dict(
                run=k,
                population=population(k),
                regression=int(k in RETEST),
                method=m,
                source=name,
                **{
                    f: s[f]
                    for f in "n v t depth M planned_q complete status last_pass first first_event worst peak guarded final band4 band6 bandactual upperactual width six output_rank work iterations retries".split()
                },
                **{
                    f: e[f]
                    for f in "accepted graded maps solver observer charged_cpu charged_wall rss".split()
                },
            )
    keys = list(JOBS) + list(NEW)
    methods = ARMS + ["seed"]
    assert len(joint) == len(keys) * len(methods)
    write("comparison.csv", [joint[k, m] for k in keys for m in methods])
    # Exact clocks only over the common accurate prefix, including setup.
    ratios = []
    for k in SERIAL:
        for m in ARMS:
            end = min(int(joint[k, t]["last_pass"]) for t in (m, "seed"))
            assert end > 0
            for field, col in (("cpu", "cpu_sum"), ("wall", "elapsed")):

                def clocks(method):
                    label, t = (
                        ("seed-timing-", "projected") if method == "seed" else ("timing-", method)
                    )
                    return [read(raw(label + k, t, r))["calls"][end - 1][col] for r in range(1, 5)]

                a, b = clocks(m), clocks("seed")
                c = [y / x for x, y in zip(a, b)]
                ratios.append(
                    dict(
                        run=k,
                        first=m,
                        second="seed",
                        k=end,
                        clock=field,
                        first_median=median(a),
                        second_median=median(b),
                        ratio=median(c),
                        low=min(c),
                        high=max(c),
                    )
                )
    write("seed_matched.csv", ratios)


if __name__ == "__main__":
    results()
