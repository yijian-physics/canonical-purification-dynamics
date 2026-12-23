"""Check marginal indexing and the coverage of the independent physics replay."""

import numpy as np

from .independent import FILE, PANELS, entropy, read


def test_noncontiguous_bell_pair():
    vector = np.zeros(512, complex)
    vector[0] = 1 / np.sqrt(2)
    vector[(1 << (8 - 2)) | 1] = 1j / np.sqrt(2)
    rho = np.outer(vector, vector.conj())
    for sites in [{2}, {8}, {0, 1, 2, 3}]:
        assert abs(entropy(rho, sites) - np.log(2)) < 1e-13
    for sites in [{1, 5}, {2, 8}]:
        assert abs(entropy(rho, sites)) < 1e-13


def test_physics_coverage():
    metrics = read(FILE)
    assert metrics.keys() == PANELS.keys()
    for label, row in metrics.items():
        assert (row["V"], row["t"]) == PANELS[label]
        assert len(row["root_gaps"]) == len(row["density_gaps"]) == 5
        assert 0 <= max(row["root_input"], *row["root_gaps"]) < 2e-6
        assert 0 <= max(row["density_gaps"]) < 1e-11
        assert row["cmi_windows"] == 16 and row["archive_windows"] == 8
        assert max(row["geometry_max"], row["archive_max"], row["entropy_identity_max"]) < 1e-10
