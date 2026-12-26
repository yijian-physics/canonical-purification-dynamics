import sys
from pathlib import Path

# Use the historical operator-basis block in this directory and the shared I/O one level up.
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from core import *
from observe import audit


def score(label, full=False, p=0.25, width=6):
    y = load(label)
    n = len(y)
    a = audit(y, p=p, width=width)
    if n >= 16 and full:
        psi, e = mps(n, 12)
        b = audit(y, psi=psi, p=p, width=0, purity=True)
        a.update({k: b[k] for k in ("purity_ref", "purity_Y", "rel_HS", "overlap_HS")})
    if n == 12 and p == 0.25:
        import ref_x

        if not (OUT / "siip12.npy").exists():
            ref_x.exact_root(12, cache=OUT / "siip12.npy")
        a.update(ref_x.score(y, np.load(OUT / "siip12.npy")))
    a["errR"] = max(max(abs(x["R"] - x["lo"]), abs(x["R"] - x["hi"])) for x in a["R_brackets"])
    a["label"] = label
    return a


def small(a):
    return {
        k: round(v, 7) if type(v) == float else v for k, v in a.items() if not isinstance(v, list)
    }


if __name__ == "__main__":
    for f in sys.argv[1:]:
        a = score(f, True)
        print(small(a), flush=True)
        json.dump(a, open(f + ".audit", "w"))
