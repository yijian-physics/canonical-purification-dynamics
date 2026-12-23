"""Test a shared cold-start and rank policy on both grids and longer paths."""

from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix

from ..compact_siip.spin import Adapter
from ..offcritical_siip.spin import local_channel
from .gaussian_study import gain, lift, frame, save, Adapter as Gaussian
from .integrate import evolve
from .ring import Adapter as Ring
from .ring_study import exact_errors
from .study import cases, measure, spin, EXTENDED, SHARED


class OpenSpin(Adapter):
    def initial(self):
        x, _ = self.open(.01, EXTENDED.cap, 2*EXTENDED.cap)
        return self.retract(x, EXTENDED.cap)[0]


def long_case(name, n, gamma, cfg, method, end=8.):
    tick = perf_counter()
    if name == "SWSSB":
        model = Ring(n, .8, "seeded")
        times = np.arange(int(4*end)+1)/4
    elif name == "S120":
        model = OpenSpin(n, gamma)
        times = [.01, .02]+list(np.arange(1, int(8*end)+1)/8)
    else:
        gram = gain(n) + gamma*np.eye(n)
        a, u = np.linalg.eigh(gram)
        x = (u*np.sqrt(.001*np.maximum(a, 0.))) @ u.T
        model = Gaussian(x, gram)
        times = [.001]+list(np.arange(1, int(8*end)+1)/8)
    prep = perf_counter()-tick
    states, info = evolve(model, times, cfg)
    info["setup"] += prep
    tick = perf_counter()
    if name == "SWSSB":
        errors = exact_errors(model, states)
    elif name == "S120":
        errors = [np.linalg.norm(matrix(y)-spin.s120.root_entropy(local_channel(n,t,gamma))[0])
                  for t, y in states]
    else:
        # Heat kernel independent of the solver's input factorization.
        errors = [lift.signed_error(frame(y), lift.frame(np.exp(-gamma*t)*lift.thermal(n,t)))
                  for t, y in states]
    info["observer"] = perf_counter()-tick
    if not np.isfinite(errors).all() or len(errors) != len(states) or states[-1][0] != end:
        raise ArithmeticError("incomplete reference check")
    key = dict(model=name, n=n, gamma=gamma, method=method, end=end)
    rows = [dict(**key, t=t, error=e) for (t, _), e in zip(states, errors)]
    return dict(**key, peak=max(errors), peak_t=states[np.argmax(errors)][0],
                final=errors[-1], **info), rows


def run():
    runs, ends = [], []
    for case in cases():
        item, rows = measure(*case, "extended", EXTENDED)
        print(case, item["peak"], item["bond"], flush=True)
        runs.append(item)
        ends.extend(rows)
    save("extended", runs)
    save("extended_endpoints", ends)
    runs, ends = [], []
    scenarios = [("SWSSB", 16, ""), ("S120", 10, 0.), ("S120", 10, 1.)]
    scenarios += [("pump", n, g) for g in (0., 1.) for n in (64, 256)]
    for case in scenarios:
        item, rows = long_case(*case, EXTENDED, "extended")
        print(case, item["peak"], item["seconds"], flush=True)
        runs.append(item)
        ends.extend(rows)
    # The uncontrolled-error prefixes already exclude the 1% goal.
    for case, end in [(scenarios[0], 8.), (scenarios[2], .125)]:
        item, rows = long_case(*case, SHARED, "controlled", end)
        runs.append(item)
        ends.extend(rows)
    save("long", runs)
    save("long_endpoints", ends)


if __name__ == "__main__":
    run()
