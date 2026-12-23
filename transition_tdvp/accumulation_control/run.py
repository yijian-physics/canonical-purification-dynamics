"""Campaign driver. Use separate fresh processes. Save the last durable prefix on timeout."""

import sys, subprocess
from .design import JOBS, schedule, inputs, ARMS, raw, save, read, TEMP, SERIAL


def launch(key, job, m, options=None, rep=1, pos=1):
    p = inputs(job)
    spec = dict(
        path=str(p),
        digest=read(p.with_suffix(".json"))["hash"],
        events=list(schedule(job)),
        limit=job["limit"],
        M=job["M"],
        opts=options or {},
    )
    req = TEMP / "requests" / (key + "-" + m + ".json")
    dest = raw(key, m, rep)
    if dest.exists() and read(dest)["stop"] != "interrupted":
        assert read(req) == spec
        return
    save(req, spec)
    try:
        code = subprocess.call(
            [sys.executable, "-Bu", "-m", __package__ + ".worker", key, m, str(rep), str(pos)],
            timeout=job["limit"] + 180,
        )
    except subprocess.TimeoutExpired:
        code = -1
    if code:
        if code not in (-1, 77) or not dest.exists():
            raise RuntimeError((code, key, m))
        data = read(dest)
        data["stop"] = "hard-wall" if code == -1 else "memory"
        save(dest, data)


def batch(arms, keys):
    for k in keys:
        order = ARMS if list(JOBS).index(k) % 2 == 0 else ARMS[::-1]
        for pos, m in enumerate(order, 1):
            if m in arms:
                launch(k, JOBS[k], m, pos=pos)


def serial():
    for k in SERIAL:
        for r in range(1, 5):
            for pos, m in enumerate(ARMS if r % 2 else ARMS[::-1], 1):
                launch("timing-" + k, JOBS[k], m, rep=r, pos=pos)


if __name__ == "__main__":
    if sys.argv[1] == "serial":
        serial()
    else:
        batch(sys.argv[1].split(","), sys.argv[2:] or list(JOBS))
