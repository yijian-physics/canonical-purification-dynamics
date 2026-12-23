"""Public entry point for the revised policy."""

from . import refined
from .refined import Policy


class Adaptive(refined.Adaptive):
    def __init__(self, n, policy=Policy(), y=None):
        super().__init__(n, policy=policy, y=y)
