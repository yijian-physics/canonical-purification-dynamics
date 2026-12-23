"""Local unitary lift with causal correction on overlapping windows."""


def make_lift(n, y=None, *, workspace_bytes=1024**3):
    """Create the tested controller from an optional normalized paired MPO.

    Use channel(j, width, kraus) or coherent(j, width, unitary) for local
    operations and duplicate() to branch with the appropriate history.
    """
    from .solver import Lift

    return Lift(n, y=y, workspace_bytes=workspace_bytes)
