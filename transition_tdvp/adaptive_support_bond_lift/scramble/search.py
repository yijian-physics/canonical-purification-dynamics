"""Calibration only. Try one unpadded extension on the original solvers."""

import threading

from .frames import frames
from .baseline import BASE, obs, old, trials
from ...context_corrected_lift.scramble.audit import max_schmidt_delta


def main():
    for mode in ("preserve", "change"):
        for f, d, _, prep, err in frames("matched", mode, 145328):
            if d not in (0, 16):
                continue
            o = obs.Observe(f, {})
            h = o.initial()
            print(mode, d, prep, err, h["motion"], h["loss"], h["optimum"])
            if d == 0:
                base = h
            else:
                print(max_schmidt_delta(base, h))
            for arm in BASE:
                path, _, r = trials(arm, f.raw, f.j)
                print(arm, r["cost"], r["status"], max(e for _, e in o.score(path)))


if __name__ == "__main__":
    threading.Thread(target=old.watchdog, daemon=True).start()
    main()
