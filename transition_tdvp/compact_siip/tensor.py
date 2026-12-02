"""Stable Frobenius distance without constructing a direct-sum tensor train."""

import numpy as np


def distance(x, y):
    """Right-QR the difference, keeping only the triangular factor at each cut."""
    if x.n != y.n:
        raise ValueError("root lengths differ")
    left_x = left_y = np.ones((1, 1))
    for a, b in zip(x.tensors[:0:-1], y.tensors[:0:-1]):
        # The implicit direct sum has just two nonzero diagonal blocks.
        top, bottom = a @ left_x, b @ left_y
        joint = np.concatenate((top, bottom), axis=0)
        triangular = np.linalg.qr(joint.reshape(len(joint), -1).T, mode="r").T
        left_x, left_y = np.split(triangular, [len(a)])
    difference = x.tensors[0] @ left_x - y.tensors[0] @ left_y
    return float(np.linalg.norm(difference))
