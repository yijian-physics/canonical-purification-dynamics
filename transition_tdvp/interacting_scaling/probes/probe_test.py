"""Checks against dense physical calculations and the published controls."""

import numpy as np
import pytest
from .observe import model, ref, exact_op, bridge, lift, norm, load, file, window, matrix_to_mpo
from . import trial, audit
from .observe import matrix
from .update import tt
from ...adaptive_spatial_siip.bridge import _target


def test_critical_join():
    # Dense signed root on both halves. The observer uses an MPO in production.
    x = ref.root(ref.rho(5, 0.5, model.TC, True))
    y = np.kron(x, x)
    b = exact_op(y @ y, lift.Op("mix", 4, 2, bridge.A))
    z = ref.root(b)
    direct = matrix(tt(_target(matrix_to_mpo(x, 5).tensors, bridge.S)))
    assert norm(direct - z) < 2e-7
    q = window(y @ y, b, y, z, 4, 2, 4)
    assert abs(q["loss"] - 0.34776713) < 1e-7 and abs(q["opt"] - 0.337401) < 1e-6


def test_full_physical_cmi_loss():
    a = ref.physical(7, 1.4, 0.85)
    b = exact_op(a, lift.Op("mix", 2, 2, bridge.A))
    q = window(a, b, ref.root(a), ref.root(b), 2, 2, 4)
    assert abs(q["loss"] - 0.10358120549682859) < 1e-9
    assert abs(q["opt"] - 0.06253088548) < 1e-8


@pytest.mark.parametrize("mag,repeat", [(0.02, False), (0.08, True)])
def test_rejected_attempt_does_not_supply_new_input(monkeypatch, mag, repeat):
    y = [np.ones((1, 4, 1))]
    calls = []

    def fake(a, op, u, policy, seconds):
        calls.append(policy.newton)
        assert np.all(a[0] == 1.0)
        a[0][:] = 0.0
        return [(u, a)], dict(
            status="complete", backend="midpoint", newton_update=mag, max_res=0.0, compression=0.0
        )

    monkeypatch.setattr(trial.ranked, "expose", fake)
    _, row = trial.expose(y, {}, 0.125, 5.0)
    assert row["redo"] == repeat and len(calls) == 1 + int(repeat)
    assert np.all(y[0] == 1.0)


def test_inventory():
    audit.audit()
