"""Launch isolated physical workers in alternating order and grade out of process."""

import subprocess, sys
from .config import JOBS, METHODS, TEMP, read, save, rawlog, events


def launch(key, job, index=0):
    for rep in range(1, job["reps"] + 1):
        order = METHODS if (index + rep) % 2 else METHODS[::-1]
        for pos, m in enumerate(order, 1):
            if m not in job.get("arms", METHODS):
                continue
            path = rawlog(key, m, rep)
            if path.exists() and read(path)["stop"] != "interrupted":
                continue
            request = dict(
                events=job.get("schedule", list(events(job))),
                opts=job.get(m, {}),
                **{k: job[k] for k in ("limit", "q", "source")},
            )
            save(TEMP / "requests" / (key + "-" + m + ".json"), request)
            try:
                code = subprocess.call(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __package__ + (".absolute" if job.get("absolute") else ".worker"),
                        key,
                        m,
                        str(rep),
                        str(pos),
                    ],
                    timeout=job["limit"] + 150,
                )
            except subprocess.TimeoutExpired:
                code = -1
            if code:
                if code not in (-1, 77):
                    raise RuntimeError(code)
                data = read(path)
                data["stop"] = "hard-wall" if code == -1 else "memory"
                save(path, data)


if __name__ == "__main__":
    for key in sys.argv[1:] or list(JOBS):
        launch(key, JOBS[key], list(JOBS).index(key))
