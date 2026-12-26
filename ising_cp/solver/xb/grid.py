from block import *
from scores import score, small
import contextlib


def one_case(n, cap, name, kw, full=False):
    with open(name + ".jsonl", "w") as f, contextlib.redirect_stdout(f):
        y = run(n, cap, name, **kw)
    a = score(name, full, p=kw.get("p", 0.25))
    a.update(
        sec=json.loads(open(name + ".jsonl").readlines()[-1])["sec"], settings=[n, cap, name, kw]
    )
    json.dump(a, open(name + ".audit", "w"))
    print(small(a), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, c, name, kw = arg.split("/", 3)
        one_case(int(n), int(c), name, json.loads(kw))
