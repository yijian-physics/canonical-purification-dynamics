"""Read-only audit of numerical S120 spatial roots and separately evaluated sign errors."""

import gzip
import hashlib
import json

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn
from .spin_runs import OUT, write_rows


def load_connected(path, time):
    with np.load(path, allow_pickle=False) as z:
        i = list(z["times"]).index(time)
        n = int(z["n"])
        tensors = [z[f"r{i}_{j}"] for j in range(n)]
    x = tn.MPS(n, max_bond=max(core.shape[-1] for core in tensors))
    x.tensors = tensors
    return x


def main():
    files = sorted((OUT / "connected").glob("*.json.gz"))
    cases = []
    signs = []
    for journal in files:
        with gzip.open(journal, "rt") as f:
            run = json.load(f)
        path = journal.with_suffix("").with_suffix(".npz")
        with np.load(path, allow_pickle=False) as z:
            assert list(z["times"]) == [s["t"] for s in run["scores"]]
        stages = sum(
            sum(key in r for key in ("first", "midpoint", "third", "fourth"))
            for r in run["rows"]
        )
        assert run["rows"][0]["kind"] == "vacuum" and run["rows"][0]["t"] == 0
        assert run["rows"][1]["kind"] == "opening"
        assert stages == sum(a["kind"] == "tdvp" for a in run["rows"]) * (
            run["spec"][8] if len(run["spec"]) > 8 else 2
        )
        opening = run["rows"][1]["t"]
        n = run["spec"][0]
        last = run["rows"][-1]
        if last["kind"] != "censored":
            assert abs(last["t"] - run["spec"][3]) < 2e-13
        for item in run["scores"]:
            if n > 10:
                break
            t = item["t"]
            m = matrix(load_connected(path, t)).real
            ev = np.linalg.eigvalsh((m + m.T) / 2)
            neg = float(np.linalg.norm(np.minimum(0, ev)))
            assert neg <= (item["signed_actual"] + 2e-10)
            signs.append(
                dict(
                    file=journal.name,
                    n=n,
                    t=t,
                    negative_part_fro=neg,
                    norm_error=abs(float(np.linalg.norm(m)) - 1.0),
                    hermitian_fro=float(np.linalg.norm(m - m.T)),
                )
            )
        cases.append(
            dict(
                file=journal.name,
                journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest(),
                tensors_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                n=n,
                opening=opening,
                force_stages=stages,
                steps=sum(a["kind"] == "tdvp" for a in run["rows"]),
                status="completed" if last["kind"] == "tdvp" else last["kind"],
                end=last["t"],
            )
        )
    write_rows(OUT / "connected_sign.csv", signs)
    return dict(
        connected_cases=len(cases),
        sign_checks=len(signs),
        force_stages=sum(a["force_stages"] for a in cases),
        tc_steps=sum(a["steps"] for a in cases),
        cases=cases,
    )


if __name__ == "__main__":
    (OUT / "verification.json").write_text(json.dumps(main(), indent=2) + "\n")
