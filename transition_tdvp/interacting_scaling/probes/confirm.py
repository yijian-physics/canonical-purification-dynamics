"""Recreate the from-zero control including the changed marginal update."""

from unittest.mock import patch
from .observe import initialize, file, save, model
from . import prepare
from .trial import expose


def update(y, j, d, u, arm, seconds):
    assert arm == "ranked"
    path, row = expose(y, {j: model.X, j + d - 1: model.X}, u, seconds)
    return path, row, None


def run():
    label = "confirm"
    if file(label).exists():
        return
    with patch.object(prepare, "apply", update):
        result = prepare.connected(7, 1.4, "ranked", False)
    save(label, result)


if __name__ == "__main__":
    initialize()
    run()
