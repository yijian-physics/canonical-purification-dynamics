import numpy as np
from scipy.sparse.linalg import expm_multiply

from ..swssb import swssb_generator, swssb_observables
from .lift import rotations, apply_rotations
from .locality import (
    arranged,
    cmi,
    collar_measures,
    one_site_cmi,
    controlled,
    event,
    optimal,
    parity,
    population,
    references,
)
from .locality_oracle import trajectory


def test_period_two_orbit_exponential_preserves_full_dimer_and_odd_references():
    n, t, alpha = 6, 0.41, 0.30
    for prep in ("uniform", "pairs"):
        p = population(n, prep)
        reference = expm_multiply(t * swssb_generator(n, alpha), p)
        np.testing.assert_allclose(
            next(references(n, alpha, prep, [t])), reference, atol=5e-16
        )


def test_controlled_dense_and_tensor_rotation_agree_on_a_wrapped_fit():
    n, c, r = 8, 0, 1
    rng = np.random.default_rng(81)
    p = rng.random(1 << n)
    p[~parity(n)] = 0
    p /= p.sum()
    v, _ = arranged(p, n, c, r)
    ch = event(0.44, 0.125)
    no = (ch @ v.reshape(8, -1)).reshape(v.shape)
    x = np.sqrt(v)
    order = [3, 0, 1, 2, 4, 5]
    # In local coordinates the first 3 axes are S, then the two B bits,
    # followed by a single composite index for E.
    to_window = lambda z: (
        z.reshape(2, 2, 2, 2, 2, -1).transpose(order).reshape(1, 32, -1)
    )
    p_window = to_window(v).sum(axis=(0, 2))
    g = rotations(p_window, ch, r, r)
    np.testing.assert_allclose(
        apply_rotations(to_window(x), g, r, r),
        to_window(controlled(x, np.sqrt(no))),
        atol=2e-15,
    )
    ip, iq = cmi(v)
    jp, jq = cmi(no)
    np.testing.assert_allclose(ip - jp, iq - jq, atol=2e-14)
    assert ip >= iq >= 0 and iq >= jq
    losses = collar_measures(p, n, c, r, 0.44, 0.125)
    assert 0 <= losses["collar1_loss"] <= losses["collar2_loss"] + 1e-14
    np.testing.assert_allclose(losses["collar2_loss"], ip - jp, atol=2e-14)
    np.testing.assert_allclose(
        one_site_cmi(p, n, c, r), swssb_observables(p, n)["cmi"][str(r)], atol=2e-14
    )


def test_global_oracle_is_orthogonal_and_attains_trace_norm_optimum():
    rand = np.random.default_rng(315)
    for m, e in ((8, 12), (16, 3)):
        x, y = rand.normal(size=(m, e)), rand.normal(size=(m, e))
        o = optimal(x, y, np.eye(m))
        np.testing.assert_allclose(o.T @ o, np.eye(m), atol=4e-14)
        spectrum = np.linalg.svd(y @ x.T, compute_uv=False)
        expected = np.linalg.norm(x) ** 2 + np.linalg.norm(y) ** 2 - 2 * sum(spectrum)
        np.testing.assert_allclose(np.linalg.norm(o @ x - y) ** 2, expected, atol=2e-12)
        np.testing.assert_allclose(optimal(x, y), o @ x, atol=5e-14)


def test_global_parity_removes_last_exterior_site_trajectory_error():
    for prep in ("uniform", "pairs"):
        rows = list(trajectory(6, 0.3, prep, (1,), dt=0.125, horizon=0.125))
        assert max(row["signed_split"] for row in rows) < 1e-8
        assert max(row["splitting"] for row in rows) > 1e-6
