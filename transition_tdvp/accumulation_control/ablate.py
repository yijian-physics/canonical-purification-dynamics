"""Single-component and horizon comparisons. All numerical options remain opt-in."""

import sys
from .design import JOBS
from .run import launch
from .grade import grade

TESTS = {
    "bare": ("local", dict(balanced=False, grow=False, feedback=False)),
    "balance": ("local", dict(grow=False, feedback=False)),
    "message": ("local", dict(balanced=False, grow=False, feedback=True)),
    "balance-message": ("local", dict(grow=False, feedback=True)),
    "grow": ("local", dict(balanced=False, grow=True, feedback=False)),
    "all": ("local", dict(balanced=True, grow=True, feedback=True)),
    "two": ("siip", dict(adaptive=False)),
    "scale": ("siip", dict(scale=0.2)),
    "seed": ("projected", dict(stopping="legacy", budget="legacy")),
    "search": ("projected", dict(predictor="projected", stopping="legacy", budget="legacy")),
    "stop": ("projected", dict(predictor="legacy", budget="legacy")),
    "trim": ("projected", dict(predictor="legacy", stopping="legacy", budget="trim")),
    "retract": ("projected", dict(predictor="legacy", stopping="legacy", budget="cut")),
    "solve": ("projected", dict(predictor="legacy", stopping="legacy", budget="solve")),
    "no-seed": ("projected", dict(predictor="legacy")),
    "no-stop": ("projected", dict(stopping="legacy")),
    "no-budget": ("projected", dict(budget="legacy")),
    "half": ("projected", dict(horizon=0.5)),
    "double": ("projected", dict(horizon=2.0)),
}


def variants():
    for key in ("s11c-5", "r11c", "s11c-20"):
        for i, (tag, (arm, options)) in enumerate(TESTS.items()):
            if key == "s11c-20" and tag not in (
                "two",
                "scale",
                "seed",
                "half",
                "double",
                "grow",
                "balance",
                "all",
            ):
                continue
            yield "probe-" + key + "-" + tag, key, tag, arm, options


if __name__ == "__main__":
    for label, key, tag, arm, opts in variants():
        if sys.argv[1:] and arm not in sys.argv[1:]:
            continue
        launch(label, JOBS[key], arm, opts)
        grade(label, JOBS[key], [arm])
