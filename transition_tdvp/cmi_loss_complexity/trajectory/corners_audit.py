"""Audit all connected paths in the two corners selected after the main grid."""

import json
from . import campaign as sim
from .audit import verify, read, timing, upper, status, near
from .corners import CASES, FOLDER, jobs, manifest
from . import uncut


def score(folder):
    if not __debug__:
        raise RuntimeError("Use assertions")
    identity = sim.identity()
    rows = []
    common = {}
    for i, m, arm in jobs():
        details = manifest(i, m)
        n, v, t, ps, meshes = CASES[i]
        path = folder / str(m) / f"{i}-{arm}"
        hist = read(path / "steps.csv.gz")
        probes = read(path / f"{arm}.csv.gz")
        preps = read(path / "preparations.csv")
        metadata = []
        for method, records in [("prep", hist), (arm, probes)]:
            info = json.loads((path / f"{method}.json").read_text())
            assert (info["n"], info["v"], info["case"], info["producer"], info["method"]) == (
                n,
                v,
                i,
                arm,
                method,
            )
            assert info["rss"] < 2048 and all(info[k] == x for k, x in identity.items())
            assert json.loads((path / f"{method}_adapter.json").read_text()) == details
            timing(records, info)
            for r in records:
                verify(r, n)
            metadata.append(info)
        a = [s for s in hist if s["phase"] == "A"]
        assert float(a[0]["t"]) == 0 and float(a[0]["error"]) < 1e-9
        near(a[-1]["t"], t)
        assert metadata[0]["status"] == a[-1]["status"] == "complete"
        if arm == "lift":
            target = [(0.0, "A", -1)]
            for time, h, anchor in sim.lift.grid([t], details["ceiling"]):
                target.extend((time, op.kind, k) for k, op in enumerate(sim.lift.strang(n, v, h)))
                target.append((time, "A", -1))
            assert target == [(float(s["t"]), s["op"], int(s["idx"])) for s in a]
        else:
            assert all(float(r["t"]) < float(s["t"]) for r, s in zip(a, a[1:]))
        assert [float(e["p"]) for e in preps] == ps
        consumed = float(a[-1]["elapsed"])
        spent = 0
        for k, e in enumerate(preps):
            p = ps[k]
            b = [s for s in hist if s["phase"] == "B" and float(s["p"]) == p]
            done = [r for r in b if r.get("loss4")]
            assert [int(s["j"]) for s in done] == (list(range(0, n - 1, 2)) if p else [])
            if arm == "ranked":
                for r in done:
                    near(r["u"], 9.0)
            near(b[-1]["error"], e["input_error"])
            pr = [s for s in probes if int(s["k"]) == k]
            z = pr[-1]
            assert b[-1]["layer_status"] == e["status"] == z["probe_status"] == "complete"
            for r in pr:
                assert float(r["p"]) == p and float(r["t"]) == t and r["digest"] == e["digest"]
                assert r["arm"] == r["producer"] == arm and int(r["j"]) == n // 2 - 1
                near(r["arg"], sim.Q)
            if arm == "ranked":
                near(z["u"], sim.U)
                near(pr[0]["error"], e["input_error"])
                common[i, p] = z
            for key in ("in4", "out4", "loss4", "motion", "best4", "overlap"):
                near(z[key], common[i, p][key])
            assert float(z["conversion"]) < 1e-8
            near(e["A"], a[-1]["elapsed"])
            consumed += float(e["B"])
            spent += float(z["elapsed"])
            near(consumed, e["cumulative_AB"])
            times = [float(e["A"]), float(e["B"]), float(z["elapsed"])]
            assert all(0 <= s <= sim.DEADLINES[k] for s, k in zip(times, "ABP"))
            peak = upper([*a, *b, *pr])
            first = next(
                (
                    f"{part}@{y['t']}#{y['idx']}"
                    for part, events in zip("ABP", (a, b, pr))
                    for y in events
                    if status(upper([y])) != "pass"
                ),
                "",
            )
            rows.append(
                dict(
                    n=n,
                    V=v,
                    t=t,
                    p=p,
                    arm=arm,
                    ceiling=details["ceiling"],
                    A_peak=upper(a),
                    A_final=a[-1]["error"],
                    A_unsplit_peak=upper([s for s in a if s["op"] == "A"]),
                    A_split_peak=upper([s for s in a if s["op"] != "A"]) if arm == "lift" else None,
                    split_only=a[-1].get("split"),
                    B_peak=upper(b),
                    P_peak=upper(pr),
                    input_error=e["input_error"],
                    final=z["error"],
                    peak=peak,
                    status=status(peak),
                    first=first,
                    A=times[0],
                    B=times[1],
                    probe=times[2],
                    standalone=sum(times),
                    amortized_ABP=consumed + spent,
                    rss=max(g["rss"] for g in metadata),
                    **{
                        key: z.get(key)
                        for key in (
                            "incremental",
                            "backend",
                            "motion",
                            "overlap",
                            "loss4",
                            "best4",
                            "loss6",
                            "best6",
                            "w",
                            "r",
                            "loss",
                            "best",
                            "refit",
                            "actual",
                            "before_cut",
                            "bond",
                        )
                    },
                )
            )
        near(consumed, metadata[0]["seconds"])
        near(spent, metadata[1]["seconds"])
    assert len(rows) == 13
    sim.save(folder / "scores.csv", rows)
    if folder == FOLDER or (folder / "uncut.csv").exists():
        # Compare actual coherent accumulation with the root-sum-square diagnostic.
        contrast = []
        for m, result in enumerate(uncut.audit(folder), 1):
            path = folder / str(m) / "0-lift"
            spin = read(path / "steps.csv.gz")
            replay = read(path / "uncut.csv.gz")
            sq = sum(
                float(r["actual"]) ** 2 for r in spin if r["phase"] == "A" and r["op"] == "mix"
            )
            endpoint = float(replay[-1]["uncut"])
            contrast.append(
                dict(
                    ceiling=result["ceiling"],
                    root_sum_square=sq**0.5,
                    uncut_endpoint=endpoint,
                    ratio=endpoint / sq**0.5,
                    net_cross_fraction=1 - sq / endpoint**2,
                )
            )
        sim.save(folder / "accumulation.csv", contrast)
    return rows
