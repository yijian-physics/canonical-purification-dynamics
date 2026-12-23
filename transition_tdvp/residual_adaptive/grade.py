"""Post-process closed trajectories. No predicted state is aligned or rescaled."""

import sys
import numpy as np
from ..adaptive_bond_scaling.design import read, save, design, path, hash_obj, sha, roots
from ..multilayer_scaling.worker import load
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.driven import matrix, ROOT_RADIUS
from .observe import metrics, loss, z, held_loss
from .run import DATA, trace, score, scratch, PLAN
from .engine import unpack, unpack_defect, square, norm


def grade(t):
    c, d, method, key, _ = t.split("-")
    h = read(trace(t))
    assert h["plan"] == sha(PLAN)
    held = c == "transfer"
    if held:
        from .transfer import transfer

        initial, events, targets, rows = transfer()
        n = len(initial).bit_length() - 1
        radius = ROOT_RADIUS
        save(
            DATA / "refs" / "transfer.json.gz",
            dict(rows=rows, schedule=hash_obj(events), D=3, radius=radius),
        )
    else:
        n, _, _, events = design(c, int(d))
        ref = read(DATA / "refs" / f"{c}.json.gz")
        all_events = design(c, ref["D"])[-1]
        assert ref["schedule"] == hash_obj(all_events) and events == all_events[: len(events)]
        rows, radius = ref["rows"], ref["radius"]
        initial = matrix(load(path(c)))
    assert hash_obj(events) == h["schedule"]
    samples = []
    for call in [None] + h["calls"]:
        i = call["event"] if call else -1
        j = max(0, i)
        if call:
            f = scratch(t) / f"{i}.npz"
            assert sha(f) == call["output"]
            with np.load(f) as data:
                y = unpack((data["a"], data["b"]), n)
                est = unpack_defect((data["defect"], data["scale"]))
        else:
            y = initial
        if held:
            target = targets[j]
            obs = dict(z=z(y))
            if j:
                row = rows[j - 1]
                obs.update(
                    z_error=norm(np.subtract(obs["z"], row["z"])),
                    z_omitted_error=norm(np.subtract(obs["z"], row["z_omitted"])),
                    z_signal=row["z_signal"],
                )
        else:
            obs = metrics(c, j, y)
            reduced = np.load(roots(c) / f"{j}.npy")
            q = np.arange(len(reduced))
            idx = np.sort(q ^ (q << 1))
            target = np.zeros_like(y)
            target[np.ix_(idx, idx)] = reduced
        if i > 0:
            supports = set()
            for sub in [call] + ([call["substep"]] if "substep" in call else []):
                for a in sub["it"]:
                    if a.get("accepted") and a.get("width"):
                        supports.add((a["left"], a["width"]))
            obs["actual"] = [
                dict(left=l, width=w, L=L, radius=rr)
                for l, w in sorted(supports)
                for L, rr in [held_loss(targets, i, l, w) if held else loss(c, i, l, w)]
            ]
        if j:
            obs.update({k: rows[j - 1][k] for k in ("omitted", "L4", "L6")})
        err = y - target
        if call and (i in (0, 1, 2, 3, 23) or i % 25 == 0 or i == h["calls"][-1]["event"]):
            delta = square(target) - square(y)
            s, v = np.linalg.eigh(target)
            w = v[:, s < 1e-4].conj().T
            obs.update(
                true_defect=norm(delta),
                est_error=norm(est - delta),
                weak_error=norm(w @ err),
                weak_defect=norm(w @ delta),
                weak_est_error=norm(w @ (est - delta)),
                min_y=float(np.linalg.eigvalsh(y)[0]),
            )
        samples.append(dict(event=i, **assess(float(norm(err)), radius), **obs))
    save(score(t), dict(run=sha(trace(t)), states=samples))
    print(t, h["stop"], "graded", len(samples) - 2, max(s["upper"] for s in samples), flush=True)


if __name__ == "__main__":
    grade(sys.argv[1])
