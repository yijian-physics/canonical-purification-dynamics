"""Generate independent infinite-chain CMI and initial-response reference data."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

from .coherent import entropy, infinite_fermion_entropy, initial_cmi_slope, spin_interval_xbasis


def rows():
    widths = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    for b in widths:
        yield ("fermion_and_s120", "initial_dI_dt", 0., b, initial_cmi_slope(b))
    for t in (.001, .01, .1, .5, 1.):
        for model, buffers in (("fermion", widths), ("s120", range(1, 9))):
            @lru_cache(None)
            def interval(length):
                if model == "fermion":
                    return infinite_fermion_entropy(length, t)
                return entropy(spin_interval_xbasis(length, t))

            for b in buffers:
                cmi = 2 * interval(b + 1) - interval(b) - interval(b + 2)
                yield (model, "cmi_nats", t, b, cmi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("model", "quantity", "time", "buffer_sites", "value"))
        writer.writerows(rows())


if __name__ == "__main__":
    main()
