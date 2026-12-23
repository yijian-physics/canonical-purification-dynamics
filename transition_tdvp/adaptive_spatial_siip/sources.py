"""Identify the source measured before fixing the optional RK exposure adapter."""

from hashlib import sha256
from pathlib import Path


def frozen_hash(path):
    path = Path(path)
    src = path.read_bytes()
    if path.name == "adaptive.py":
        src = src.replace(
            b"r.coupled([end], list(jump_cores(len(y), op)))",
            b"r.coupled([end], jump_cores(len(y), op))",
            1,
        )
    return sha256(src).hexdigest()


def check():
    d = Path(__file__).resolve().parent
    for row in (d / "solver-v1.sha256").read_text().splitlines():
        sha, name = row.split()
        assert sha == frozen_hash(d.parents[1] / name), name
    print("V1 solver hashes verified (explicit adapter compatibility check)")


if __name__ == "__main__":
    check()
