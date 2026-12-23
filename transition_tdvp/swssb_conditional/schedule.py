"""Alternative symmetric orderings of the same local finite physical channels."""


def centers(n, step, schedule):
    if schedule == "spatial":
        return list(range(n))
    if schedule == "cycling":
        # Coprimality is unnecessary because the start advances on every
        # second step and both clockwise and counterclockwise orders occur.
        sign = 1 if step % 2 == 0 else -1
        return [((step // 2) + sign * j) % n for j in range(n)]
    if schedule == "layers":
        return [j for k in range(3) for j in range(k, n, 3)]
    raise ValueError("unknown channel ordering")
