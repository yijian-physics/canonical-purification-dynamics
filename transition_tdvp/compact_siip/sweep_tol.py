"""Rank-aware stopping criterion for a finite-channel Newton correction."""


def inflation(ranks, target, cap):
    """Estimate relative growth of cubic environments across interior cuts.

    Include the current trial and budget one more direction per cut, subject to
    the bond cap and the two physical support dimensions.  The comparison is
    against the accepted input, so a growing trial cannot relax its own test.
    """
    cores = target.tensors
    if len(ranks) != len(cores) + 1:
        raise ValueError("one frame rank is required on each boundary and cut")
    right = [1] * len(cores)
    for j in range(len(cores) - 1, 0, -1):
        right[j - 1] = min(cap, right[j] * cores[j].shape[1])
    left = 1
    base = work = 0
    for i, core in enumerate(cores[:-1]):
        left = min(cap, left * core.shape[1])
        r = core.shape[-1]
        trial = max(int(ranks[i + 1]), r)
        enlarged = max(trial, min(left, right[i], trial + 1))
        base += r**3
        work += enlarged**3
    return (work - base) / max(1, base)


def newton_rtol(p, scale, ranks, target):
    """Bound relaxation when one-direction growth costs at least 50% extra."""
    if target is None or not p.inexact:
        return p.rtol
    relaxed = max(p.rtol, min(0.002, p.inexact / max(scale, 1.0e-15)))
    if relaxed == p.rtol or inflation(ranks, target, p.cap) >= 0.5:
        return p.rtol
    return relaxed
