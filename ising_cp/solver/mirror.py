"""Projection onto the exact reflection sector of the complete uniform layer."""

from physics import *
from refine import rediscover, reduce_right, physical, site, join


def mirror(y):
    return [x.transpose(2, 1, 0) for x in y[::-1]]


def add(a, b):
    y = [np.concatenate((a[0], b[0]), axis=2)]
    for u, v in zip(a[1:-1], b[1:-1]):
        z = np.zeros((len(u) + len(v), 4, u.shape[-1] + v.shape[-1]))
        z[: len(u), :, : u.shape[-1]] = u
        z[len(u) :, :, u.shape[-1] :] = v
        y.append(z)
    y.append(np.concatenate((a[-1], b[-1]), axis=0))
    return y


def project(y):
    v = mirror(y)
    odd = dist(y, v) / 2
    z = add(y, v)
    z[0] /= 2 * np.sqrt(1 - odd**2)
    return z, odd


def trim(z, cap):
    a, lab = rediscover(z)
    for i in range(len(z) - 1):
        tags = join(lab[i], site)
        g, u, lab[i + 1], _ = reduce_right(a[i].reshape(len(tags[0]), -1).T, tags, cap, 1.0e-12)
        a[i] = u.T.reshape(len(lab[i][0]), 4, -1)
        a[i + 1] = np.tensordot(g.T, a[i + 1], axes=1)
    a[-1] /= np.linalg.norm(a[-1])
    return [physical(t) for t in a]
