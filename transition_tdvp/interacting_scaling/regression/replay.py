"""Run each direct transfer in a fresh process with the original guards."""

import gzip, hashlib, json, os, subprocess, sys, threading
from pathlib import Path
from time import process_time, perf_counter
from dataclasses import asdict
from ...adaptive_local_lift.transfers import run as legacy
from ...adaptive_spatial_siip import transfer_runs as tr
from ...scaling_adaptive_siip import transfer
from ...scaling_adaptive_siip.cross import watchdog
from ...compact_siip import ranked
from ..ranked import tune

HERE = Path(__file__).resolve().parent
ARMS = ("ranked", "tuned", "adaptive")
CASES = tr.direct_grid()


def path(i, arm):
    return HERE / "logs" / f"{i}-{arm}.json.gz"


def run(i, arm):
    assert __debug__ and all(os.environ[k] == "1" for k in tr.THREADS)
    sys.addaudithook(tr.ban_archives)
    threading.Thread(target=watchdog, daemon=True).start()
    case = CASES[i]
    t = perf_counter()
    c = process_time()
    if arm == "adaptive":
        # Physical transfer callbacks include seam swaps and the sign of gain terms.
        data = legacy.simulate("direct", i, "new")
    else:
        policy = ranked.Policy() if arm == "ranked" else tune.policy("tuned")
        solver = ranked if arm == "ranked" else tune
        data = transfer.measured(tr, solver, case, policy)
        data.update(policy=asdict(policy))
    data.update(
        wall=perf_counter() - t,
        cpu=process_time() - c,
        rss_total=tr.rss(),
        case=asdict(case),
        arm=arm,
        id=i,
    )
    modules = (legacy, legacy.channels, legacy.observer, tr, transfer, ranked, tune)
    data["sources"] = {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }
    s = json.dumps(data, allow_nan=False, default=tr.encoding, separators=(",", ":"))
    out = path(i, arm)
    out.parent.mkdir(exist_ok=True)
    with out.open("xb") as f:
        f.write(gzip.compress(s.encode(), mtime=0))
    print(
        i,
        case.family,
        case.prep,
        arm,
        round(data["wall"], 2),
        round(data["rss_total"], 1),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]), sys.argv[2])
    else:
        for i in range(len(CASES)):
            for arm in ARMS[:: (-1 if i % 2 else 1)]:
                if not path(i, arm).exists():
                    subprocess.run(
                        [sys.executable, "-Bu", "-m", __spec__.name, str(i), arm], check=True
                    )
