"""Measure isolated integrator-process peak RSS and elapsed time, without scoring."""
import argparse
import json
import platform
import resource
import subprocess
import sys
from time import perf_counter
from .ring_reference import OUT
from .ring_runs import Case,integrate


def single(n,chi,arm,t):
    start=perf_counter();attempts=0
    for info,_ in integrate(Case(n,.44,chi,arm,stop=t)):
        attempts+=info["kind"]=="attempt"
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes, Linux reports KiB.
    return dict(n=n,chi=chi,arm=arm,T=t,alpha=.44,attained=info.get("end",info["t"]),
                attempts=attempts,wall_s=perf_counter()-start,process_peak_MiB=peak/(2**20 if sys.platform=="darwin" else 1024),
                platform=platform.platform(),python=platform.python_version())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one",nargs=4,metavar=("N","CHI","ARM","T"))
    args=parser.parse_args()
    if args.one:
        n,c,m,t=args.one;print(json.dumps(single(int(n),int(c),m,float(t))))
    else:
        with (OUT/"resource_checks.jsonl").open("w") as f:
            for n,c,t in ((8,4,8),(14,4,.2),(14,24,.2)):
                for m in ("A-PCG","G-P"):
                    cmd=[sys.executable,"-m",__spec__.name,"--one",str(n),str(c),m,str(t)]
                    f.write(subprocess.check_output(cmd,text=True));f.flush()
