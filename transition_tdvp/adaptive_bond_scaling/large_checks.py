"""Cross-check large.Observer at every event on smaller physical references."""

import json

import numpy as np

from ..multilayer_scaling.driven import matrix
from .design import DATA, design, read, ref, roots
from .large import LOSS_RADIUS, ROOT_RADIUS, WIDTHS, Observer, gate


def validate(case):
    n, _, p, events = design(case, 5)
    r = Observer(n)
    even = np.asarray([i for i in range(2**n) if bin(i).count("1") % 2 == 0])
    errors = {"input": 0.0, "root": 0.0, "omitted": 0.0, "kick": 0.0, "bath": 0.0, "score": 0.0}
    physical = read(ref(case))["rows"]

    def compare(i):
        dense = np.load(roots(case) / f"{i}.npy")
        gap = matrix(r.root)
        gap[np.ix_(even, even)] -= dense
        key = "root" if i else "input"
        errors[key] = max(errors[key], float(np.linalg.norm(gap)))
        if i == len(events):
            for index, amp in ((0, -0.85), (1, 1.2j)):
                x = [np.eye(4)[0].reshape(1, 4, 1)] * n
                x[-1] = amp * np.eye(4)[index * 2].reshape(1, 4, 1)
                view = matrix(x)
                view[np.ix_(even, even)] -= dense
                errors["score"] = max(
                    errors["score"], abs(r.score(x)[0] - float(np.linalg.norm(view)))
                )

    compare(0)
    for event, actual in zip(events, physical):
        op = event["op"]
        j = event["j"]
        out = r.bath(j, p) if op == "bath" else r.kick(j, gate(0))
        assert event["event"] == actual["event"] and j == actual["j"] and op == actual["op"]
        errors[op] = max(errors[op], *(abs(out[f"L{w}"] - actual[f"L{w}"]) for w in WIDTHS))
        errors["omitted"] = max(errors["omitted"], abs(r.omitted - actual["omitted"]))
        compare(event["event"])
    assert actual["event"] == len(events)
    assert max(errors["kick"], errors["bath"]) < LOSS_RADIUS and max(errors.values()) < ROOT_RADIUS
    print(case, errors, flush=True)
    return {"case": case, "events": len(events), "max_abs": errors}


if __name__ == "__main__":
    report = [validate(f"{n}b{p}") for p in ("weak", "half") for n in (9, 11)]
    (DATA / "large_checks.json").write_text(json.dumps(report, indent=2) + "\n")
