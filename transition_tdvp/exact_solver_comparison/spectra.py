"""Export the independent reference Schmidt spectrum at each sampled time, including midpoints."""
from collections import defaultdict
import gzip
import json
import numpy as np

from transition_tdvp.benchmarks import get_model
from transition_tdvp.swssb_relaxation import UniformOddStart
from .diagnostics import Scorer
from .summary import RESULTS, all_cases


def main():
    requested = defaultdict(set)
    for case in all_cases().values():
        times = case.grid()
        if times[0] > 0:
            times = np.r_[0., times]
        key = case.model, case.n, case.alpha, case.chi
        requested[key].update(times)
        requested[key].update(times[:-1] + np.diff(times) / 2)
    with gzip.open(RESULTS / "reference_spectra.jsonl.gz", "wt") as stream:
        for (name, n, alpha, chi), times in sorted(requested.items()):
            if name == "swssb":
                model = UniformOddStart(n, alpha)
            else:
                model = get_model("swssb" if name == "swssb_local" else name, n, alpha)
            scorer = Scorer(model, chi)
            for time in sorted(times):
                record = dict(model=name, n=n, alpha=alpha, chi=chi, time=float(time),
                              **scorer.representation(time))
                stream.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
