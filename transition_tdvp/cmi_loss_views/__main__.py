"""Build all data and pages in a temporary directory before publishing outputs."""

from argparse import ArgumentParser
from filecmp import cmp
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .figures import export
from .measurements import HERE, collect, require, write_data


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare to local outputs without writing"
    )
    check = parser.parse_args().check
    data, provenance = collect()
    print("Base", provenance["base"])
    print("Verified", len(provenance["sha256"]), "archived inputs")
    print(", ".join(f"{len(rows)} {name}" for name, rows in data.items()))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root / "data", data, provenance)
        export(root / "figures", data)
        for src in sorted(root.glob("*/*")):
            dest = HERE / src.relative_to(root)
            if check:
                require(dest.is_file() and cmp(src, dest, shallow=False), f"Mismatch in {dest}")
            else:
                dest.parent.mkdir(exist_ok=True)
                copyfile(src, dest)
    print("Rebuild identical to saved outputs" if check else "Saved data and figures")


if __name__ == "__main__":
    main()
