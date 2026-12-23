"""Check the old cap-32 implementation against every archived state through kick two."""

from .design import DATA, design, save, read, roots, path
from .score import dense
from ..noncommuting_drive import worker as w, protocol
from ..multilayer_scaling.worker import digest, load
from ..multilayer_scaling.grade import assess
import numpy as np


def replay():
    case = "11dweak"
    prior = read(protocol.log("dweak-lift"))
    y = load(path(case))
    assert digest(y) == prior["input"]
    ctrl, y = w.setup(y, "lift", 25, {})
    assert digest(y) == prior["entered"]
    rows = []
    for e, a in zip(design(case, 5)[-1][:12], prior["calls"]):
        z, info, kind = w.advance(ctrl, y, e, 900, 1.0e-12)
        h = digest(z)
        assert h == a["output"]
        i = e["event"]
        g = assess(dense(z, np.load(roots(case) / f"{i}.npy")), 2.0e-7)
        rows.append(dict(event=i, op=e["op"], digest=h, discard=info["discard"], **g))
        y = z
    assert all(x["point"] == "pass" for x in rows[:-1]) and rows[-1]["point"] == "miss"
    save(DATA / "cap_control.json", rows)


if __name__ == "__main__":
    replay()
