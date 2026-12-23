"""Rebuild the Test B tables with depths clustered by seeded circuit and preparation."""

from collections import Counter, defaultdict
from statistics import median
import csv, gzip, io, json, sys
from .baseline import HERE
from .audit import arm, records, release, prev
from ...adaptive_support_bond_lift.scramble import analysis as original

MAIN = ("adaptive", "joint", "ranked")


def diagnostics(key, s, r, base):
    item = original.diagnostics(key, s, r if r["arm"] == "ranked" else dict(r, arm="joint"), base)
    item["arm"] = r["arm"]
    item.update(
        ci=s["ci"],
        co=s["co"],
        fixed_bin="low" if s["loss"] <= 1e-4 else "high" if s["loss"] >= 0.1 else "middle",
        converted=s["conversion"],
        guard=s["margin"],
        setup_digest=s["setup_digest"],
        different_target_hash=not s.get("goal_agrees", True),
    )
    if "entry" in r:
        q = r["entry"]["queries"]
        item.update(
            excess=r["true_pre"] - r["actual"]["optimum"],
            actual_ci=r["actual"]["ci"],
            actual_co=r["actual"]["co"],
            estimated_peak=r["bill"]["estimated_peak"],
            responses=sum(bool(x.get("response")) for x in q),
        )
        selected = next(x for x in q if (x["w"], x["r"]) == (r["w"], r["r"]))
        item.update(response_selected=bool(selected.get("response")))
    return item


def groupby(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def table(states):
    return [
        diagnostics(key, s, r, states[key[:-1] + (0,)])
        for key, s in states.items()
        for r in s["arms"]
    ]


def cluster_rows(data):
    keys = ("group", "case", "mode", "seed", "arm")
    for key, cluster in groupby(data, *keys).items():
        first, last = cluster[0], cluster[-1]
        yield dict(
            zip(keys, key),
            n=len(cluster),
            passes=sum(original.passed(r) for r in cluster),
            depths=",".join(str(r["depth"]) for r in cluster),
            last=last["depth"],
            start=first["guarded_peak"],
            end=last["guarded_peak"],
            peak=max(r["guarded_peak"] for r in cluster),
            median_s=median(r["total_attempted_s"] for r in cluster),
            total_s=sum(r["total_attempted_s"] for r in cluster),
            loss0=first["fixed_loss"],
            loss_end=last["fixed_loss"],
            motion0=first["motion"],
            motion_end=last["motion"],
            spectrum=last["schmidt_delta"],
            contacts=sum(bool(x.get("touch")) for x in cluster),
            preserved=sum(bool(x.get("preserved")) for x in cluster),
            budgets=sum(x["reason"] == "budget" for x in cluster),
        )


def matched_rows(states):
    for key, s in states.items():
        report = s["matched"]
        if not report:
            continue
        for name in ("adaptive", "joint"):
            x = report[name]
            yield dict(
                zip(prev.KEYS, key),
                arm=name,
                dstar=report["geometry"]["optimum"],
                oracle=report["oracle"],
                ci=report["geometry"]["ci"],
                co=report["geometry"]["co"],
                loss=report["geometry"]["loss"],
                exterior=report["projection"],
                **{k: v for k, v in x.items() if k != "queries"},
            )


def summary(states, rows, pairs):
    primary = [x for x in rows if x["group"] == "primary" and x["arm"] in MAIN]

    def collect(rows, names):
        return {
            "/".join(k): original.bucket([r for r in sub if r["arm"] in MAIN])
            for k, sub in groupby(rows, *names).items()
        }

    # Statistics describe first attempts, including over-budget solves.
    matched = {}
    for name, group in groupby(pairs, "case").items():
        fields = {}
        for kind, rs in groupby(group, "arm").items():
            fields[kind[0]] = {
                key: median(r[key] for r in rs)
                for key in ("dstar", "target_error", "outside", "true_pre", "training", "excess")
            }
        matched[name[0]] = dict(n=len(group) // 2, **fields)
    obs_s = sum(s["matched"]["observer_s"] for s in states.values() if s["matched"])
    all_controls = [
        r
        for r in rows
        if len(states[tuple(r[k] for k in ("group", "case", "mode", "seed", "depth"))]["arms"]) == 5
    ]
    identical = {
        f"{x}_{y}": sum(
            arm(s, x)["final_digest"] == arm(s, y)["final_digest"]
            for s in states.values()
            if len(s["arms"]) == 5
        )
        for x, y in (("predict", "joint"), ("drift", "adaptive"))
    }
    return dict(
        release=release(states),
        counts=Counter(s["group"] for s in states.values()),
        primary=original.bucket(primary),
        inventories=collect(rows, ["group"]),
        families=collect(rows, ["group", "case", "mode"]),
        fixed_classes=collect(primary, ["fixed_bin"]),
        controls=original.bucket(all_controls),
        cold_digest_matches=identical,
        observed_s=obs_s,
        matched=matched,
        reexported=sum(s["reexport"] != s["setup_digest"] for s in states.values()),
        maximum_reexport_delta=max(s["reexport_delta"] for s in states.values()),
        base_input_differences=sum(not s.get("archived_input", True) for s in states.values()),
        base_target_differences=sum(not s.get("archived_target", True) for s in states.values()),
        paired_target_differences=sum(not s["goal_agrees"] for s in states.values()),
        conversion=max(
            v["error"] + v["tail"]
            for s in states.values()
            if s["conversion_detail"]
            for v in s["conversion_detail"].values()
        ),
        rss_mib=max(r["rss_mib"] for r in rows),
        matched_three_way=sum(
            all(arm(s, a)["decision"] == "pass" for a in MAIN)
            for s in states.values()
            if s["group"] == "primary"
        ),
    )


def csv_table(data):
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(dict.fromkeys(k for r in data for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(data)
    return buf.getvalue()


def build(states=None, write=False):
    if states is None:
        states = records()
    rows = table(states)
    matches = list(matched_rows(states))
    stats = summary(states, rows, matches)
    files = {
        "diagnostics.csv.gz": csv_table(rows),
        "matched.csv": csv_table(matches),
        "clusters.csv": csv_table(list(cluster_rows(rows))),
        "summary.json": json.dumps(stats, sort_keys=True, allow_nan=False, indent=1) + "\n",
    }
    for name, payload in files.items():
        f = HERE / name
        if write:
            f.write_bytes(
                gzip.compress(payload.encode(), mtime=0)
                if name.endswith(".gz")
                else payload.encode()
            )
        else:
            assert (
                gzip.decompress(f.read_bytes()).decode() if name.endswith(".gz") else f.read_text()
            ) == payload
    return rows, matches, stats


if __name__ == "__main__":
    a, b, c = build(write="--write" in sys.argv)
    print(len(a), len(b), c["release"])
