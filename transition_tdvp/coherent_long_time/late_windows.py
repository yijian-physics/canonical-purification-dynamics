"""Find sufficient all-future S120 windows for fixed-bond polynomial roots."""

import csv
from fractions import Fraction as F
from functools import lru_cache
from .moment_root import all_later, identity_lower
from .replica import SpinClocks, spectral_moments, outward_decimal
from .moment_run import OUT


def windows(n):
    @lru_cache(maxsize=None)
    def state(k):
        test = SpinClocks(n, F(k, 512))
        cm = spectral_moments(test, 8)[1]
        return cm

    for epsilon in (F(1, 1000), F(1, 10000), F(1, 1000000)):
        for degree in (0, 1, 3):
            left, right = 0, 4096
            if all_later(None, state(right), degree) > epsilon:
                raise RuntimeError("insufficient horizon")
            while right - left > 1:
                mid = (right + left) // 2
                if all_later(None, state(mid), degree) <= epsilon:
                    right = mid
                else:
                    left = mid
            cm = state(right)
            yield dict(
                n=n,
                target=float(epsilon),
                degree=degree,
                bond=(1, 4, 26)[(0, 1, 3).index(degree)],
                first_passing_grid_time=right / 512,
                grid_spacing=1 / 512,
                upper=outward_decimal(all_later(None, cm, degree)),
                identity_lower=float(
                    (identity_lower(cm) * 10**12).__floor__() / 10**12
                ),
            )


def main():
    with (OUT / "late_windows.csv").open("w") as f:
        writer = None
        for n in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            for result in windows(n):
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(result), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(result)
            f.flush()


if __name__ == "__main__":
    main()
