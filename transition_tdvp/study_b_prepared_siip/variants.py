"""Small ablation jobs with isolated process accounting."""

import json, subprocess, sys


def jobs():
    variants = dict(
        fixed=dict(adaptive=False),
        one=dict(first_only=True, tighten=False),
        full=dict(increment=False),
        legacy_seed=dict(seed=0.65),
        tight=dict(scale=0.4, steps=3, iterations=32, adaptive=False),
        lowcap=dict(cap=36, high=36),
        nocompress=dict(cap=128, high=128, incoming=0.0, adaptive=False, tighten=False),
    )
    for key in ["s9v0.5", "i7v1.4t0.85", "l9v0.5k6", "i9v1.4t0.85"]:
        for name, opts in variants.items():
            if key.startswith("l") and name not in ("one", "tight", "full", "legacy_seed"):
                continue
            yield [f"variants/{key}-{name}", key, "projected", json.dumps(dict(opts=opts))]


if __name__ == "__main__":
    for job in jobs():
        subprocess.run([sys.executable, "-Bu", "-m", __package__ + ".driver", *job], check=True)
