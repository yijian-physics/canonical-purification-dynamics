"""Alternating fresh-process timings and a held-out five-site decision frozen on N=4."""

from .pump import Settings
from .pump_grid import launch
from .pump_runs import tables


def main():
    for rep in range(3):
        arms = ("S-PCG", "S-II-P") if rep % 2 == 0 else ("S-II-P", "S-PCG")
        for arm in arms:
            launch(
                Settings(
                    arm=arm,
                    n=4,
                    cap=16,
                    work=16,
                    mesh=0.055,
                    rtol=0.0001,
                    iterations=4,
                    repeat=rep,
                    group="timing_primary",
                )
            )
            launch(
                Settings(
                    arm=arm,
                    n=4,
                    cap=8,
                    work=16,
                    mesh=0.12,
                    rtol=0.001,
                    iterations=2,
                    stop=2.0,
                    repeat=rep,
                    group="timing_restricted",
                )
            )
    # Separate five-site confirmation of each arm's selection at 1e-3.
    # These are the faster identity/product choices on the N=4 coarse native training grid.
    for arm, metric in (("S-PCG", "product"), ("S-II-P", "identity")):
        launch(
            Settings(
                arm=arm,
                n=5,
                cap=16,
                work=16,
                mesh=0.1,
                rtol=0.0003,
                iterations=3,
                metric=metric,
                stop=16.0,
                group="chosen",
            )
        )
    tables()


if __name__ == "__main__":
    main()
