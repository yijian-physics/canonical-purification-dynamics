"""Execute the repository's test collections in separate Python processes.

Standalone historical experiments include different modules with identical names.
Isolation gives each suite its own imports. Three legacy tests also query the
current Git commit and therefore need a checkout with its Git metadata.
"""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import subprocess
import sys

DIRECTORIES=(".github/scripts","automatic_rank_opening","factor_tdvp","factor_tdvp_accelerated",
             "factor_tdvp_comparison","galerkin_sylvester_tdvp","half_petz_evolution",
             "kraus_tdvp_handoff","transition_tdvp")


def run(folder):
    drivers={
        "automatic_rank_opening":[("test_automatic_rank_opening.py","--outdir",[]),
                                  ("test_rank_opening_mps.py","--outdir",["--n","4"])],
        "kraus_tdvp_handoff":[("test_automatic_rank_opening.py","--outdir",[])],
        "half_petz_evolution":[("test_half_petz_evolution.py","--out",["--n","4","--steps","2","--time",".1"])]}
    if folder in drivers:
        messages=[]
        for name,flag,extra in drivers[folder]:
            with TemporaryDirectory(prefix="tdvp-driver-") as dest:
                proc=subprocess.run([sys.executable,folder+"/"+name,flag,dest,*extra],
                                    capture_output=True,text=True)
                if proc.returncode:
                    return folder,proc.returncode,proc.stdout+proc.stderr
                messages.append(name+" "+" ".join(extra)+" executable benchmark passed")
        return folder,0,"\n".join(messages)
    proc=subprocess.run([sys.executable,"-m","pytest","-q",folder],
                        capture_output=True,text=True)
    return folder,proc.returncode,proc.stdout+proc.stderr


if __name__=="__main__":
    ok=True
    with ThreadPoolExecutor(max_workers=3) as pool:
        for folder,code,output in pool.map(run,DIRECTORIES):
            print(folder,flush=True)
            print(output,flush=True)
            ok=ok and not code
    sys.exit(0 if ok else 1)
