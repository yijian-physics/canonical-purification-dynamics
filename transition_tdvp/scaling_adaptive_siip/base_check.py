"""Run the review's audits in place. Compare regenerated CSVs without opening them for writing."""

import io
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

PIN = "33327cc9c4e3f408e7463afcfb8513d8debcef3d"


def check():
    root = Path.cwd()

    def clean():
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == PIN
        assert not subprocess.check_output(["git", "status", "--porcelain"])

    clean()
    sys.path.insert(0, str(root))
    from transition_tdvp.adaptive_spatial_siip import verify

    assert verify.ROOT == root
    original = Path.open
    seen = []

    class Compare(io.StringIO):
        def __exit__(self, *args):
            assert self.getvalue() == self.src.read_text(), self.src
            seen.append(self.src)
            return super().__exit__(*args)

    def substitute(path, mode="r", *args, **kwargs):
        if mode == "w":
            assert path.suffix == ".csv" and path.is_file()
            f = Compare()
            f.src = path
            return f
        return original(path, mode, *args, **kwargs)

    with patch.object(Path, "open", substitute):
        verify.audit()
    clean()
    print("Regenerated and matched", len(seen), "tables in memory.")


if __name__ == "__main__":
    check()
