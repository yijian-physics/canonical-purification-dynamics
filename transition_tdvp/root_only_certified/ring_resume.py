"""Resume fixed cold midpoint from a committed numerical checkpoint after a wall cutoff."""
from dataclasses import replace
import gzip,json,resource,sys
from time import perf_counter
import numpy as np
from .ring_native import OUT,load,fetch,pack,evolve,_json


def continue_native(c,refresh=False):
    if c.adaptive!="fixed" or c.warm:raise ValueError("resume requires fixed cold stages")
    old=OUT/replace(c,continuation_seconds=0,sign_budget=c.prior_sign_budget or c.sign_budget,prior_sign_budget=0).name
    if not (old/"run.jsonl.gz").exists():return c.name,"original still pending"
    prior=load(old)
    if prior[-2]["kind"]=="completed":return c.name,"original completed"
    reason=prior[-2].get("reason")
    if reason!="wall_budget" and not (reason=="uncertified_stored_sign" and c.sign_budget>c.prior_sign_budget>0):return c.name,"original numerical stop"
    dest=OUT/c.name;dest.mkdir(exist_ok=True);log=dest/"run.jsonl.gz"
    if log.exists() and not refresh:return c.name,"cached"
    start=perf_counter()
    rows=prior[:-2];rows[0]=dict(rows[0],case=vars(c),continued_from=old.name,prior_seconds=prior[-1]["seconds"])
    stored={};k=0
    with np.load(old/"path.npz") as data:
        for row in rows:
            if "checkpoint" in row:
                k=row["checkpoint"];x=fetch(data,k,c.n)
                stored[f"x{k}"],stored[f"q{k}"]=pack(x)
    t=prior[-2]["t"];j=max(row.get("index",0) for row in rows)
    rows.append(dict(kind="resumed",t=t,previous_stop=reason,continued_from=old.name))
    journal=dest/"journal.partial"
    def line(r):return json.dumps(r,default=_json,allow_nan=False,separators=(",",":"))+"\n"
    with journal.open("w") as fout:
        for row in rows:fout.write(line(row))
        for row,x in evolve(replace(c,seconds=c.continuation_seconds),x,t,j):
            if row["kind"]=="initial":continue
            if row.get("accepted"):
                k+=1;row.update(checkpoint=k,root_bond=x.bond)
                stored[f"x{k}"],stored[f"q{k}"]=pack(x)
            if "elapsed" in row:row["elapsed"]+=prior[-1]["seconds"]
            rows.append(row);fout.write(line(row));fout.flush()
        sec=perf_counter()-start
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024)
        fout.write(line(dict(kind="resources",seconds=prior[-1]["seconds"]+sec,
                        continuation_seconds=sec,rss_mib=max(rss,prior[-1]["rss_mib"]))))
    tmp=dest/"path.tmp.npz";np.savez_compressed(tmp,**stored);tmp.replace(dest/"path.npz")
    with gzip.open(log.with_suffix(".tmp"),"wb") as out:out.write(journal.read_bytes())
    log.with_suffix(".tmp").replace(log);journal.unlink()
    return c.name,rows[-1]["kind"],rows[-1]["t"]
