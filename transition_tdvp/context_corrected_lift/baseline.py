"""Fresh runs of the three published calibration witnesses, before tuning."""

from pathlib import Path
import csv, json, threading
import numpy as np
from ..cmi_loss_complexity import interior as m
from ..cmi_loss_complexity.scramble.span import diagnose
from ..cmi_loss_complexity.trajectory import campaign as sim
from ..cmi_loss_complexity.trajectory.uncut import act


def reproduce():
    rows = []
    for r in csv.DictReader((m.HERE / "probes.csv").open()):
        n = int(r["n"])
        if n > 9 or r["kind"] != "main" or r["bin"] != "low":
            continue
        v, t, p = map(float, (r["v"], r["t"], r["p"]))
        j = n // 2 - 1
        a = m.ref.bath_layer(m.ref.rho(n, v, t), p)
        x = m.ref.root(a)
        y = m.matrix_to_mpo(x, n)
        assert m.sha(b"".join(c.tobytes() for c in y.tensors)) == r["digest"]
        b = a + m.Q * (m.flip(a, j, 2) - a)
        z = m.ref.root(b)
        u, g, meta = m.run_gate(y.tensors, j)
        path, s = m.run_ranked(y.tensors, j, 4 if n < 9 else 8)
        e = max(
            np.linalg.norm(
                m.matrix(m.tt(state))
                - m.ref.root(a + (-0.5 * np.expm1(-2 * h)) * (m.flip(a, j, 2) - a))
            )
            for h, state in path
        )
        assert (
            s["status"] == "complete"
            and path[-1][0] == m.END
            and s["seconds"] < (4 if n < 9 else 8)
        )
        rows.append(
            dict(
                n=n,
                v=v,
                t=t,
                p=p,
                window=meta["r"],
                ranked=e,
                v2=np.linalg.norm(m.matrix(u) - z),
                **m.geometry(a, b, x, z, n, j, j - 1, 4),
            )
        )
    assert len(rows) == 68 and sum(r["window"] == 4 for r in rows) == 48
    assert [sum(r[k] + 2e-6 < 0.01 for r in rows) for k in ["d", "v2", "ranked"]] == [68, 7, 68]
    return rows


def accumulation():
    y = m.local.Adaptive(5)
    a = x = raw = sim.ref.rho(5, 64, 0.0)
    loss = peak = largest = ss = k = 0
    for t, h, _ in sim.lift.grid([0.2], 0.0025):
        for i, op in enumerate(sim.lift.strang(5, 64, h)):
            l, w, g, cut = y.step(op)
            b = sim.exact_op(a, op)
            z = sim.ref.root(b) if op.kind == "mix" else sim.exact_op(x, op)
            if op.kind == "mix":
                k += 1
                loss = max(loss, m.loss(a, b, 5, {op.j, op.j + 1}, l, w)[-1])
            e = np.linalg.norm(act(x, 5, l, w, g) - z)
            largest = max(e, largest)
            ss += e**2
            raw = act(raw, 5, l, w, g)
            a, x = b, z
            peak = max(peak, np.linalg.norm(raw - x))
    final = np.linalg.norm(raw - x)
    assert k == 320 and loss < 8.22e-5 and abs(final - 0.0250983) < 1e-6
    return dict(
        mixes=k,
        loss=loss,
        largest=largest,
        peak=peak,
        final=final,
        rss_error=np.sqrt(ss),
        cross_share=1 - ss / final**2,
    )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    r = dict(span=list(diagnose()), drift=accumulation())
    print(r["span"][:2], r["drift"])
    r["low"] = reproduce()
    print("68 low-loss rows verified", m.rss())
    Path(__file__).with_suffix(".json").write_text(json.dumps(r, indent=1, default=int) + "\n")
