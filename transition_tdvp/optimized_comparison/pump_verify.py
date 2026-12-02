"""Verify archives, journals, signed scores, restart provenance and certificate rollbacks."""

import gzip, hashlib, json
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..vacuum_spatial_tdvp.observers import score
from .pump_runs import OUT


def main():
    counts = dict(
        cases=0,
        completed=0,
        censored=0,
        root_archives=0,
        checkpoints=0,
        scored=0,
        accepted_steps=0,
        stage_receipts=0,
        strict_runs=0,
        strict_rejections=0,
        root_replays=0,
    )
    hashes = {}
    for journal in sorted(OUT.glob("*.json.gz")):
        with gzip.open(journal, "rt") as stream:
            d = json.load(stream)
        s = d["summary"]
        rows = d["journal"]
        scores = d["scored"]
        assert rows[0]["kind"] == "vacuum" and rows[0]["t"] == 0
        assert rows[1]["kind"] == "opening" and rows[1]["t"] == s["opening"]
        assert all(
            r["kind"] == "tdvp"
            and r["step"] == i + 1
            and len(r["stages"]) == s["order"]
            for i, r in enumerate(rows[2:])
        )
        assert all(a["t"] < b["t"] for a, b in zip(rows, rows[1:]))
        assert s["completed"] == (
            s["reached"] == s["target_time"] and s["failure"] is None
        )
        assert rows[-1]["t"] == s["reached"] and all(
            v["lower"] <= v["upper"] + 1e-13 for v in scores
        )
        assert max(r["upper"] for r in scores) == s["peak_upper"]
        assert len(scores) == len(rows) if s["n"] <= 6 else len(scores) <= len(rows)
        sc = {r["t"]: r for r in scores}
        archive = OUT / (s["case"] + ".npz")
        if d.get("parent"):
            p = OUT / (d["parent"]["case"] + ".json.gz")
            assert hashlib.sha256(p.read_bytes()).hexdigest() == d["parent"]["sha256"]
        with np.load(archive, allow_pickle=False) as arc:
            for k, t in enumerate(arc["times"]):
                x = tn.MPS(s["n"])
                x.tensors = [arc[f"x{k}_{j}"] for j in range(x.n)]
                x.center = x.n - 1
                x.max_bond = x.bond_dimension()
                z = score("pump", t, x, pump_cap=96)
                assert (
                    abs(z["signed_upper"] - sc[t]["upper"]) < 1e-8
                    and abs(tn.norm(x) - 1) < 1e-9
                ), (archive, t)
                counts["root_replays"] += 1
        for r in rows[2:]:
            for st in r["stages"]:
                force = st["force"]
                assert force["full_residual"] >= 0 and st["source_fro_radius"] >= 0
                assert (force["ambient_residual"] is not None) == (s["arm"] == "S-PCG")
        counts["cases"] += 1
        counts["completed" if s["completed"] else "censored"] += 1
        counts["root_archives"] += 1
        counts["scored"] += len(scores)
        counts["accepted_steps"] += len(rows) - 2
        counts["stage_receipts"] += sum(len(v["stages"]) for v in rows)
        counts["checkpoints"] += sum(v["grid"] for v in scores)
        for p in (journal, archive):
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    for path in sorted(OUT.glob("*.strict.gz")):
        with gzip.open(path, "rt") as stream:
            q = json.load(stream)
        clock = 0.0
        density = 0.0
        absolute = 0.0
        for a in q["attempts"]:
            assert (
                abs(clock - a["t0"]) < 1e-12
                and abs(density - a["prior_density"]) < 1e-12
                and abs(absolute - a["prior_absolute"]) < 1e-12
            )
            if a["accepted"]:
                clock = a["t1"]
                density += a["increment"]
                absolute += a["telescope_abs"]
                assert a["endpoint_bound"] <= q["summary"]["target"]
            else:
                counts["strict_rejections"] += 1
        assert clock == q["summary"]["reached"]
        assert all(s["error"] <= s["cert"] + 2e-7 for s in q["accepted"])
        counts["strict_runs"] += 1
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "verification.json").write_text(
        json.dumps(dict(counts=counts, sha256=hashes), indent=2) + "\n"
    )
    print(counts)


if __name__ == "__main__":
    main()
