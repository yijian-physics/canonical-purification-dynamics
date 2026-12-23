"""Observer-only recovery for an SVD nonconvergence before a solver call."""

import argparse
from hashlib import sha256
from pathlib import Path
import threading
import numpy as np
from scipy.linalg import svd
from . import run, observer


def complete(index, path):
    target = run.destination("frozen", index, path)
    if target.exists():
        return
    part = target.with_suffix(".part")
    saved = path / (target.name + ".prefix")
    if part.exists() and not saved.exists():
        part.rename(saved)
    prefix = list(run.read(saved)) if saved.exists() else []
    expected = observer.DEPTHS[: len(prefix)]
    assert tuple(b["d"] for b in prefix) == expected
    base = {}
    failures = []
    original_frames = observer.frames
    original_svs = observer.svs

    def continuation(name, mode, seed):
        for k, item in enumerate(original_frames(name, mode, seed)):
            f, d, _, _, _ = item
            if d in expected:
                assert prefix[k]["setup_digest"] == run.digest(f.raw)
                if k == 0:
                    observer.Observe(f, base).initial()
            else:
                yield item

    class Resumed(observer.Observe):
        def __init__(self, f, working):
            super().__init__(f, base)

    def cuts(raw):
        # Change only the local observer SVD driver and check reconstruction.
        y = observer.tt(raw)
        y.move_center(0)
        result = []
        for i in range(y.n - 1):
            a = y.tensors[i]
            m = a.reshape(-1, a.shape[-1])
            try:
                u, s, v = np.linalg.svd(m, full_matrices=False)
            except np.linalg.LinAlgError as exc:
                assert np.isfinite(m).all()
                u, s, v = svd(m, full_matrices=False, lapack_driver="gesvd")
                gap = float(np.linalg.norm((u * s) @ v - m))
                assert gap < 1.0e-10
                failures.append(
                    dict(
                        cut=i + 1,
                        shape=m.shape,
                        reason=str(exc),
                        gap=gap,
                        matrix_digest=sha256(m.tobytes()).hexdigest(),
                    )
                )
            y.tensors[i + 1] = np.tensordot(s[:, None] * v, y.tensors[i + 1], axes=(1, 0))
            result.append(s.tolist())
        return result

    run.frames, run.Observe, observer.svs = continuation, Resumed, cuts
    try:

        def records():
            yield from prefix
            for b in run.one("frozen", *list(run.schedule("frozen"))[index]):
                b["recovery"] = dict(
                    driver="gesvd on failure",
                    events=list(failures),
                    digest=sha256(Path(__file__).read_bytes()).hexdigest(),
                )
                failures.clear()
                yield b

        run.write(target, records())
    finally:
        run.frames, run.Observe, observer.svs = original_frames, observer.Observe, original_svs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("idx", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    threading.Thread(target=run.watchdog, daemon=True).start()
    complete(args.idx, args.out)
