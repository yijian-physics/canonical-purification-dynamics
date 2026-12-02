"""Finite-window descriptive slopes of signed errors on fixed common observations."""
import csv
import gzip
from collections import defaultdict
import numpy as np
from .analysis import write_csv
from .general import OUT


def run():
    specs={r["id"]:r for r in csv.DictReader(open(OUT/"general_endpoints.csv"))}
    series=defaultdict(list)
    with gzip.open(OUT/"general_observations.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            s=specs[r["id"]]
            if s["arm"] in ("S-PCG","S-II-P") and s["mesh"]=="adaptive" and s["tol"] in ("0.0001","1e-05") and s["linear"]=="1e-07" and s["seed"]=="0.001" and s["growth"]=="0":
                series[r["id"]].append((float(r["time"]),float(r["cp_error"])))
    result=[]
    for name,measurements in series.items():
        s=specs[name]
        windows=((.2,2.),(1.,8.)) if s["model"]=="swssb" else ((.004,.04),(.04,.5))
        for lo,hi in windows:
            data=[v for v in measurements if lo<=v[0]<=hi and v[1]>1e-12]
            if len(data)<4 or data[-1][0]<hi:continue
            x,y=np.array(data).T
            def fit(xx,yy):return float(np.polyfit(np.log(xx),np.log(yy),1)[0])
            full=fit(x,y)
            variants=[full,fit(x[1:],y[1:]),fit(x[:-1],y[:-1])]
            result.append(dict(id=name,model=s["model"],n=s["n"],chi=s["chi"],arm=s["arm"],lo=lo,hi=hi,count=len(x),
                log_log_slope=full,endpoint_omission_min=min(variants),endpoint_omission_max=max(variants),
                max_error=max(y),min_error=min(y),endpoint_ratio=y[-1]/y[0]))
    write_csv(OUT/"growth_windows.csv",result)


if __name__=="__main__":run()
