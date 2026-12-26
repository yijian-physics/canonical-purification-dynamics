"""Production schedule for the two strong-Z cap series."""

import sys
from series import series
from zsolve import schedule

if __name__ == "__main__":
    n, cap = map(int, sys.argv[1:3])
    stages = [(int(p) if float(p).is_integer() else p, plan) for p, plan in schedule(0.4, cap)]
    series(n, cap, 2.1, "e", stages, name=sys.argv[3])
