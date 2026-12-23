"""Group-held-out descriptive models and matching at a fixed exposure."""

from collections import Counter
from itertools import combinations
import csv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from .interior import HERE, VSET
from ..dynamical_markov.lift_run import save


def table(f):
    with (HERE / f).open() as fh:
        return list(csv.DictReader(fh))


def load():
    def number(x):
        if not x:
            return None
        try:
            return float(x)
        except ValueError:
            return x

    data = [{k: number(v) for k, v in r.items()} for r in table("probes.csv")]
    projected = {
        (float(q["v"]), float(q["t"]), float(q["p"])): q for q in table("conditioning.csv")
    }
    assert len(projected) == 192
    for x in data:
        if x["n"] == 9 and x["kind"] == "main":
            z = projected[x["v"], x["t"], x["p"]]
            assert z["digest"] == x["digest"] and int(z["dim"]) <= x["max_dim"]
            x["ritz"] = float(z["ratio"])
    return data


def cv(X, y, groups, binary):
    pred = np.empty(len(y))
    for v in VSET:
        test = groups == v
        train = ~test
        z = (X - X[train].mean(0)) / np.maximum(1e-8, X[train].std(0))
        z = np.column_stack([np.ones(len(z)), z])
        A = z[train]
        b = y[train]
        reg = np.eye(A.shape[1])
        reg[0, 0] = 0
        if binary:

            def obj(w):
                t = A @ w
                return np.sum(np.logaddexp(0, t) - b * t) + 0.5 * w @ reg @ w, A.T @ (
                    expit(t) - b
                ) + reg @ w

            res = minimize(
                obj, np.zeros(A.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 1000}
            )
            assert res.success
            pred[test] = expit(z[test] @ res.x)
        else:
            beta = np.linalg.solve(A.T @ A + reg, A.T @ b)
            pred[test] = z[test] @ beta
    return pred


def predict(data):
    report = []
    predictions = []
    for target in ("seconds", "no_pass", "accuracy", "scratch", "rss"):
        complete = target in ("seconds", "accuracy")
        b = [r for r in data if not complete or r["ranked_status"] in ("pass", "loss")]
        col = lambda k: np.array([r[k] for r in b])
        lg = lambda k: np.log(np.maximum(col(k), 1e-12))
        loss = np.log10(np.maximum(col("loss"), 1e-10))
        binary = target in ("accuracy", "no_pass")
        if binary:
            y = (col("ranked_status") != "pass").astype(float)
        elif target == "seconds":
            y = lg("ranked_s")
        elif target == "scratch":
            y = np.log1p(
                col("scratch_bytes") + col("tile_cache") + col("history_bytes") + col("real_cache")
            )
        else:
            y = lg("ranked_rss")
        size = [col("n") == n for n in (7, 9)]
        # All core probes enter the same midpoint algorithm. Record actual linear kernels.
        base = [
            *size,
            col("methods") == "tile",
            col("methods") == "pivot+tile",
            lg("root"),
            lg("output"),
            lg("velocity"),
            lg("update"),
            lg("motion"),
            lg("bond"),
            lg("condition"),
            lg("ritz"),
            col("entropy"),
            np.maximum(0, col("output") - 80),
        ]
        measured = [
            *base,
            lg("max_dim"),
            lg("work_rank"),
            lg("matvecs"),
            lg("iterations"),
            lg("max_res"),
        ]
        groups = col("v")
        losses = {}
        for name, params in [
            ("null", []),
            ("loss", [loss]),
            ("size", size),
            ("size+loss", size + [loss]),
            ("complexity", base),
            ("complexity+loss", base + [loss]),
            ("measured", measured),
            ("measured+loss", measured + [loss]),
        ]:
            X = np.column_stack(params) if params else np.empty((len(y), 0))
            pred = cv(X, y, groups, binary)
            losses[name] = (pred - y) ** 2
            score = lambda e: np.mean(e) if binary else np.sqrt(np.mean(e))
            by = [score(losses[name][groups == v]) for v in VSET]
            report.append(
                dict(
                    target=target,
                    model=name,
                    n=len(b),
                    spearman=spearmanr(loss, y).statistic,
                    metric="Brier" if binary else "log RMSE",
                    score=score(losses[name]),
                    R2=1 - losses[name].sum() / np.sum((y - y.mean()) ** 2),
                    **dict(zip(map(str, VSET), by)),
                )
            )
            if name in ("complexity", "complexity+loss"):
                for r, val, pr in zip(b, y, pred):
                    predictions.append(
                        dict(
                            target=target,
                            model=name,
                            n=r["n"],
                            v=r["v"],
                            t=r["t"],
                            p=r["p"],
                            loss=r["loss"],
                            observed=val,
                            predicted=pr,
                        )
                    )
    save(HERE / "prediction.csv", report)
    save(HERE / "predicted.csv.gz", predictions)


def matched(data):
    candidates = []
    low = []
    for a, b in combinations(data, 2):
        if a["n"] != b["n"] or a["t"] != b["t"]:
            continue
        if a["loss"] > b["loss"]:
            a, b = b, a
        if a["bin"] == b["bin"] == "low" and a["v"] != b["v"] and a["p"] == b["p"]:
            low.append(
                dict(
                    n=a["n"],
                    t=a["t"],
                    p=a["p"],
                    v1=a["v"],
                    v2=b["v"],
                    L1=a["loss"],
                    L2=b["loss"],
                    lift1=a["lift"],
                    lift2=b["lift"],
                    ranked1=a["ranked"],
                    ranked2=b["ranked"],
                    motion1=a["motion"],
                    motion2=b["motion"],
                )
            )
        if a["methods"] != b["methods"] or b["loss"] < max(5 * max(a["loss"], 1e-10), 0.001):
            continue
        if min(a["motion"], b["motion"]) < 0.01:
            continue
        dif = [abs(np.log(a[k] / b[k])) for k in ("root", "output", "update", "velocity", "motion")]
        if max(dif[:4]) > np.log(1.25) or dif[-1] > np.log(1.20):
            continue
        candidates.append((np.linalg.norm(dif), a, b))
    pairs = []
    used = set()
    for distance, a, b in sorted(candidates, key=lambda k: k[0]):
        if any(r["digest"] in used for r in [a, b]):
            continue
        used.update([a["digest"], b["digest"]])
        pair = dict(n=a["n"], t=a["t"], method=a["methods"], distance=distance)
        for i, r in enumerate([a, b]):
            for (
                k
            ) in "v p loss root output update velocity motion ritz ranked_s ranked_status".split():
                pair[k + str(i)] = r[k]
        if a["ranked_status"] == b["ranked_status"] == "pass":
            pair["ratio"] = b["ranked_s"] / a["ranked_s"]
        pairs.append(pair)
    print(
        "same-p low checks",
        len(low),
        "motion and rank matches",
        len(pairs),
        Counter(x["n"] for x in pairs),
    )
    save(HERE / "matched.csv", pairs)
    save(HERE / "low.csv", low)


def main():
    data = load()
    core = [x for x in data if x["kind"] == "main" and x["n"] <= 9]
    assert len(core) == 576
    predict(core)
    matched(core)
    coverage = []
    for kind, n, g in sorted({(x["kind"], x["n"], x["bin"]) for x in data}):
        b = [r for r in data if (r["kind"], r["n"], r["bin"]) == (kind, n, g)]
        coverage.append(
            dict(
                kind=kind,
                n=int(n),
                group=g,
                count=len(b),
                strong=sum(r["v"] * r["t"] >= 1 and r["motion"] >= 0.05 for r in b),
                stationary=sum(r["motion"] < 0.01 for r in b),
                optimal=sum(r["opt"] + r["margin"] < 0.01 for r in b),
                v2=sum(r["lift_status"] == "pass" for r in b),
                **{
                    status: sum(r["ranked_status"] == status for r in b)
                    for status in ["pass", "loss", "time", "memory", "uncertain"]
                },
            )
        )
    save(HERE / "coverage.csv", coverage)


if __name__ == "__main__":
    main()
