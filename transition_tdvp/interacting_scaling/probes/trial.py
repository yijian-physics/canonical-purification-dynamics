"""An opt-in finite exposure policy for the projected S-II-P solver."""

from time import perf_counter as now, process_time
from .update import ranked, metrics, size, rss


def expose(y, op, u, seconds):
    start = now()
    cpu = process_time()
    initial = ranked.Policy(newton=1, rtol=0.00025, inexact=0.000005)
    path, info = ranked.expose([x.copy() for x in y], op, u, policy=initial, seconds=seconds)
    first = metrics(info)
    mag = info.get("newton_update")
    redo = (
        info["status"] == "complete"
        and info["backend"] == "midpoint"
        and (mag is None or mag > 0.06 or info["compression"] > 0.0004 or info["max_res"] > 0.0021)
    )
    if redo:
        path, info = ranked.expose(
            [x.copy() for x in y],
            op,
            u,
            policy=ranked.Policy(),
            seconds=max(0.0, seconds - (now() - start)),
        )
    row = metrics(info)
    row.update(
        arm="trial",
        seconds=now() - start,
        cpu=process_time() - cpu,
        rss=rss(),
        trial=first,
        mag=mag,
        redo=redo,
        **size(path[-1][1]),
    )
    return path, row
