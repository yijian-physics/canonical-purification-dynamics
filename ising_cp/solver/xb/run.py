from grid import one_case
from refine import post
import sys

if __name__ == "__main__":
    n, D, cap = map(int, sys.argv[1:4])
    name = sys.argv[4]
    p = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
    one_case(n, cap, name, dict(D=D, iters=10, steps=3, shift=0.006, p=p))
    post(name, name + "_s", cap, 2, 1, 12, 0.01, 1.0, D, p)
