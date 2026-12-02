"""Independent SWSSB scoring, finite-ring information and attainable reference bonds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

from ..swssb import (_entropy, _generator, _marginal, _ring_orbits, make_swssb,
                     stationary_populations, swssb_generator, swssb_observables)
from .scan_tdvp import parity_round

OUT = Path(__file__).with_name("results") / "scan"
RATES = (.15, .30, .35, .40, .44, .48, .50, .55, .65, .80)
SIZES = (6, 8, 10, 12)
HELD_OUT = (.40, .48)
TIMES = (0., 1., 2., 4., 6., 8.)
LATE_TIMES = (16., 32., 64., 128.)
LOCAL_TIMES = (0., .25, .5)
TARGETS = (1e-2, 1e-3, 1e-4)


def caps(n):
    """Include intermediate caps to resolve rate dependence hidden by powers of two."""
    intermediate={6:(3,5,6,7),8:(6,10,12,14),10:(6,10,12,14,20,24),12:(6,10,12,14,20,24,28,40,48)}
    return sorted(set([2**i for i in range(1,n//2+1)]+list(intermediate.get(n,()))))


def populations(n, alpha, preparation, times):
    """Scoring trajectory only. Uniform preparation permits exact translation lumping."""
    if preparation not in ("uniform", "local"):
        raise ValueError("unknown dynamical preparation")
    if preparation == "uniform":
        odd, representatives, index, sizes = _ring_orbits(n)
        generator = _generator(n, alpha, representatives, index)
        state = sizes.astype(float) / len(odd)
        def unpack(masses):
            p = np.zeros(2**n)
            p[odd] = (masses / sizes)[index[odd]]
            return p
    else:
        model = make_swssb(n, alpha)
        generator, state = model.generator, model.initial.copy()
        def unpack(p):
            return p.copy()
    last = 0.
    for t in times:
        if t != last:
            state = expm_multiply((t-last)*generator, state)
        yield unpack(state)
        last = t


def profiles(p, n):
    ring = swssb_observables(p, n)
    def entropy(sites):
        return _entropy(_marginal(p, sites, n))
    local = {}
    # Ordered arc A B C. At least w+1 exterior sites on the other side separate C and A.
    for width in range((n-3)//2 + 1):
        a, b, c = [0], list(range(1, 1+width)), [1+width]
        local[str(width)] = dict(cmi=entropy(a+b)+entropy(b+c)-entropy(b)-entropy(a+b+c),
                                 mi=entropy(a)+entropy(c)-entropy(a+c))
    return dict(full_exterior_cmi=ring["cmi"], local=local, defect=ring["defect_density"],
                fidelity=ring["fidelity"])


def representation(x, n):
    by_cut, spectra = [], []
    for cut in range(1, n):
        s = np.linalg.svd(x.reshape(2**cut,-1), compute_uv=False)
        by_cut.append(s)
        p = s**2
        p = p[p>0]
        spectra.append(dict(cut=cut, schmidt=s.tolist(), entropy=float(-p @ np.log(p))))
    data = {}
    for chi in caps(n):
        floor = max(np.linalg.norm(s[chi:]) for s in by_cut)
        y, _, _ = parity_round(x, n, chi, normalize=False)
        unit=y/np.linalg.norm(y)
        data[str(chi)] = dict(floor=float(floor), tt_raw=float(np.linalg.norm(y-x)),
                              tt_normalized=float(np.linalg.norm(unit-x)),
                              tt_negative=float(np.linalg.norm(np.minimum(unit,0.))),
                              tt_minimum=float(unit.min()))
    return dict(cuts=spectra, bonds=data)


def write_references():
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT/"reference.jsonl.gz", "wt", compresslevel=4) as out:
        for n in SIZES:
            for alpha in RATES:
                steady = stationary_populations(n, alpha)
                reference_sets = [("uniform", TIMES+LATE_TIMES), ("stationary", (0.,))]
                if alpha in (.15,.44,.80):
                    reference_sets.append(("local", LOCAL_TIMES))
                for prep, times in reference_sets:
                    trajectory = (steady,) if prep == "stationary" else populations(n,alpha,prep,times)
                    for t,p in zip(times,trajectory):
                        root=np.sqrt(np.maximum(p,0.))
                        retained=root[root>1e-12*root.max()]
                        row=dict(n=n,alpha=alpha,preparation=prep,time=t,
                                 diagonal_force_min_retained=float(2*retained.min()),
                                 diagonal_force_condition=float(retained.max()/retained.min()),
                                 distance_stationary_l1=float(np.linalg.norm(p-steady,1)),
                                 normalization=float(p.sum()), min_population=float(p.min()),
                                 **profiles(p,n), **representation(root,n))
                        out.write(json.dumps(row,allow_nan=False)+"\n")
    # Independent full-space check validates radius, time and orbit multiplicities.
    checks=[]
    for n, alpha in ((6,.44),(8,.4),(10,.48),(12,.80)):
        p0=next(populations(n,alpha,"uniform",[0.]))
        full=expm_multiply(8*swssb_generator(n,alpha),p0)
        reduced=next(populations(n,alpha,"uniform",[8.]))
        checks.append(dict(n=n,alpha=alpha,time=8.,full_reduced_l1=float(np.linalg.norm(full-reduced,1)),
                           stationary_residual=float(np.linalg.norm(swssb_generator(n,alpha)@stationary_populations(n,alpha),1))))
    (OUT/"reference_checks.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    write_references()
