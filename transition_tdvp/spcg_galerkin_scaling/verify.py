"""Cross-check the deposited artifacts, censoring and hashes after the last writer exits."""
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from PIL import Image
from .general import OUT,LOG
from .manifest import digest


def run():
    root=OUT.parent
    if list(OUT.rglob("*.partial")):raise ValueError("unfinished archive in results")
    rows=[json.loads(s) for s in (OUT/"manifest.jsonl").read_text().splitlines()]
    paths=[r["path"] for r in rows]
    if len(paths)!=len(set(paths)):raise ValueError("duplicate manifest entry")
    for r in rows:
        if digest(root/r["path"])!=r["sha256"]:raise ValueError("stale hash for "+r["path"])
    general={r["id"]:r for r in csv.DictReader(open(OUT/"general_endpoints.csv"))}
    assert set(general)=={p.name for p in LOG.glob("*.gz")}
    count=Counter()
    for f in sorted(LOG.glob("*.gz")):
        with gzip.open(f,"rt") as stream:events=[json.loads(l) for l in stream]
        m=events[0];last=events[-2]
        accepted=[r for r in events if r["kind"] in ("initial","accepted")]
        endpoints=[r for r in accepted if r["time"]==m["spec"]["stop"]]
        completed=general[f.name]["completed"]=="True"
        assert last["kind"]!="exception",(f,last["message"])
        assert bool(endpoints)==completed
        assert bool(general[f.name]["endpoint_cp"])==completed
        assert abs(float(general[f.name]["attained"])-accepted[-1]["time"])<1e-13
        count["accepted_checkpoints"]+=len(accepted)-1
        count["completed" if completed else "censored"]+=1
    for folder in ("general","tensor","ring/runs","ring/references"):
        for f in (OUT/folder).glob("*.gz"):
            if str(f.relative_to(root)) not in paths:raise ValueError("missing index for "+str(f))
    plots=sorted(root.rglob("*.png"))
    for f in plots:
        with Image.open(f) as im:im.verify()
    links=0
    for md in root.glob("*.md"):
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)",md.read_text()):
            if "://" in target or target.startswith("#"):continue
            if not (md.parent/target.split("#")[0]).exists():raise ValueError(f"{md.name} has a missing target {target}")
            links+=1
    out=dict(indexed=len(paths),tiers=Counter(v["tier"] for v in rows),general=count,
             verified_figures=len(plots),relative_links=links)
    (OUT/"verification.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":run()
