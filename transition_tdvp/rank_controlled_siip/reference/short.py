from math import sqrt


def radius(n, t):
    """Open odd-length XX plus diagonal fields, V=.5, rate .15."""
    if n % 2 != 1 or n < 5 or t < 0:
        raise ValueError("requires odd n >= 5 and t >= 0")
    m = n // 2
    cd = 8 * ((m - 2) * 1.8**2 + 2 * 1.3**2)
    cx = 4 * (0.8 * m * sqrt(8) + 0.5 * (m - 1) * sqrt(40))
    static = t**3 * (cd / 24 + cx / 12)
    mu = 0.15 * (n - 1) * t
    jumps = 2 * t**2 * sqrt(7.48 + 5.6**2 * t**2) * sqrt(mu / 5 + mu**2 / 9)
    return sqrt(2) * (static + jumps)
