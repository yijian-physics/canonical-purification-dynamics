"""Follow-up comparison. No new parameter choices or changes to the primary suite."""

import sys
from .design import JOBS, ARMS, raw, read, scored, schedule
from .run import launch
from .grade import grade
from .ablate import TESTS
from .tables import write, rows
from .resource import KEYS

METHOD, OPTS = TESTS["seed"]
NEW = {}
for base, depth, q in [
    ("r11a", 6, 0.00115),
    ("r9b", 3, 0.0025),
    ("r11c", 8, 0.00053),
    ("r9d", 3, 0.0017),
]:
    j = JOBS[base]
    NEW["additional-" + base] = dict(j, kind="shuffle", depth=depth, M=depth * j["m"], q=q)


def origin(key, j):
    if key in KEYS:
        return "resource-" + key
    if key in ("s11c-5", "s11c-20", "r11c"):
        return "probe-" + key + "-seed"
    if all(e["op"] == "rotate" or e["q"] >= 0.04 for e in schedule(j)):
        # Both policies call the identical inherited branch for every map.
        return key
    return "economy-" + key


def execute(transfer):
    for i, (k, j) in enumerate((NEW if transfer else JOBS).items()):
        if transfer:
            for pos, m in enumerate(ARMS if i % 2 == 0 else ARMS[::-1], 1):
                launch(k, j, m, pos=pos)
            grade(k, j)
        label = origin(k, j)
        if label.startswith("economy-"):
            launch(label, j, METHOD, OPTS)
            grade(label, j, [METHOD])


def combine():
    events, results, stops = [], [], []
    for k, j in {**JOBS, **NEW}.items():
        label = origin(k, j)
        policies = [(label, METHOD, OPTS if label != k else {}, "seed")]
        if k in NEW:
            policies.extend((k, m, {}, "transfer") for m in ARMS)
        for name, m, p, tag in policies:
            if name == k and tag == "seed":
                assert all(
                    not c["info"]["small_exposure"]
                    for c in read(raw(k, m))["calls"]
                    if "output" in c and c["j"] >= 0
                )
            ev, s, t = rows(name, j, m, p, read(scored(name)), tag)
            results.append(dict(s, parent=k))
            events.extend(dict(r, parent=k) for r in ev)
            stops.append(dict(t, parent=k, tag=tag))
    write("economy.csv", results)
    write("economy_events.csv", events)
    write("economy_completion.csv", stops)


if __name__ == "__main__":
    if "--run" in sys.argv:
        execute("--transfer" in sys.argv)
    else:
        combine()
