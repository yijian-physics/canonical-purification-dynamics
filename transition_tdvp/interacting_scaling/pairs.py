"""Fresh workers in alternating order. Refuse to overwrite any measured pair."""

import json, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = __package__


def repeats():
    settings = json.loads((HERE / "policies.json").read_text())
    for i, side in enumerate(settings["alternating"]):
        r = i // 2
        spec = dict(n=7, v=0.5)
        if side == "lift":
            name = f"pair{r}"
            path = HERE / "lift" / f"{name}.json.gz"
            spec.update(arm="new", study="screen", options=settings["new"])
            module = d + ".harness"
        else:
            name = f"timing/pair{r}"
            path = HERE / "ranked" / f"{name}.json.gz"
            spec.update(arm="tuned")
            module = d + ".ranked.screen"
        if not path.exists():
            subprocess.run(
                [sys.executable, "-Bu", "-m", module, name, json.dumps(spec)], check=True
            )
        print(path.name, side, flush=True)


if __name__ == "__main__":
    repeats()
