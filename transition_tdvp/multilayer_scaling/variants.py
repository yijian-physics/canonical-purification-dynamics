"""One-coordinate diagnostics and prospective, common depth policy."""

from math import sqrt
import sys
from .config import JOBS, read, save, OUT, sha, HERE
from .run import launch
from .grade import grade, path


def budget(m):
    scale = 1 / sqrt(m)
    return dict(incoming=0.0019 * scale, cut=0.0007 * scale, local=0.0027 / m, steps=3)


def designs():
    for m, changes in [
        (
            "siip",
            dict(
                trim=dict(incoming=0.00005),
                cut=dict(cut=0.00004),
                rtol=dict(rtol=0.0003),
                absolute={},
                iters=dict(iterations=36),
                seed=dict(seed=0.7),
                second=dict(local=1.0e-9),
                local=dict(local=0.0027 / 25),
                scale=dict(scale=0.2),
                budget=budget(25),
            ),
        ),
        (
            "lift",
            dict(
                split=dict(cut=3e-6),
                directions=dict(m=40),
                fixed=dict(adapt=False),
                memory=dict(carry=False),
                exterior=dict(eps=3e-6),
            ),
        ),
    ]:
        for tag, kw in changes.items():
            yield (
                "test-" + tag,
                dict(
                    JOBS["s11c-5"],
                    reps=1,
                    arms=[m],
                    **{m: kw},
                    absolute=tag == "absolute",
                    parent="s11c-5",
                ),
            )
    for key in [
        "s9c-5",
        "s9a-5",
        "s9b-5",
        "s9d-5",
        "r9a",
        "r9b",
        "r9c",
        "r9d",
        "z9a",
        "z9b",
        "z9c",
        "z9d",
        "r11c",
        "r13c",
        "g11c-0",
    ]:
        j = JOBS[key]
        yield (
            "hold-" + key,
            dict(j, reps=1, arms=["siip"], depth=5, siip=budget((j["n"] // 2) * 5), parent=key),
        )


VARIANTS = dict(designs())
if __name__ == "__main__":
    for i, (k, j) in enumerate(VARIANTS.items()):
        if sys.argv[1] != "all" and not k.startswith(sys.argv[1]):
            continue
        launch(k, j, i)
        if not path(k).exists():
            grade(k, j)
