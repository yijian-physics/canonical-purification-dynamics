"""Study-only variant that copies selected singular vectors as charge blocks."""

import numpy as np

from ..root_only_certified import ring_tt as tt


def rounded(x, cap, tol=2e-14):
    a, q = tt._move_right(x.a.copy(), x.q.copy(), np.arange(2))
    total = float(np.linalg.norm(a[0]))
    if total == 0:
        return tt.scale(x, 0), 0.0
    loss = 0.0
    for j in range(x.n - 1):
        l, d, r = a[j].shape
        flat = a[j].reshape(l * d, r)
        row = (q[j][:, None] ^ np.arange(2)).ravel()
        parts = []
        for p in (0, 1):
            left = np.flatnonzero(row == p)
            right = np.flatnonzero(q[j + 1] == p)
            u, s, vh = np.linalg.svd(flat[np.ix_(left, right)], full_matrices=False)
            parts.append((left, right, u, s, vh))
        singular = np.concatenate([s for _, _, _, s, _ in parts])
        order = np.argsort(-singular, kind="stable")
        count = max(1, min(cap, np.count_nonzero(singular > tol * total)))
        kept = order[:count]
        loss += np.sum(singular[order[count:]] ** 2)
        pref = np.zeros((l * d, count))
        carry = np.zeros((count, r))
        q[j + 1] = (kept >= len(parts[0][3])).astype(int)
        offset = 0
        for left, right, u, s, vh in parts:
            selected = np.flatnonzero((kept >= offset) & (kept < offset + len(s)))
            k = kept[selected] - offset
            pref[np.ix_(left, selected)] = u[:, k]
            carry[np.ix_(selected, right)] = s[k, None] * vh[k]
            offset += len(s)
        a[j] = pref.reshape(l, d, count)
        a[j + 1] = (carry @ a[j + 1].reshape(r, -1)).reshape(count, d, -1)
    return tt.Train(a, q), float(np.sqrt(loss))


def retract(x, cap):
    state, cut = rounded(x, cap)
    retained = np.linalg.norm(state.a[-1])
    if retained <= 0 or not np.isfinite(retained):
        raise ArithmeticError("invalid root norm")
    total = np.hypot(retained, cut)
    distance = (cut / total) * np.sqrt(2 / (1 + retained / total))
    return tt.scale(state, 1 / retained), float(distance)
