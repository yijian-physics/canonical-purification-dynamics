"""Independent checks for the SWSSB channel-loss experiment."""

import numpy as np

from ..swssb_unconditioned.lift import Dense, clock, step
from ..swssb_unconditioned.reference import cmi, initial, populations
from ..swssb_unconditioned.sampler import advance_population, initial_population
from .swssb import _table, _words, information, summarize, trace
from .swssb_mps import sample


def test_one_clock_loss_and_seam_order():
    rng = np.random.default_rng(911)
    for n, r in ((8, 0), (8, 1), (9, 2)):
        for center in (0, n // 2, n - 1):
            for flat in (rng.dirichlet(np.ones(2**n)), initial(n, "seeded")):
                kernel = clock(0.8, 0.125)
                p = _table(flat, center, n, r)
                q = kernel @ p
                np.testing.assert_array_equal(_words(p, center, n, r), flat)
                a = cmi(flat, n, center, r, 3)
                b = cmi(_words(q, center, n, r), n, center, r, 3)
                np.testing.assert_allclose(information(p, q, kernel), (a, a-b),
                                           atol=2e-14, rtol=1e-10)


def test_conserved_reweighting_loss_bound():
    n = 8
    for alpha in (0, 0.44, 0.8, 1):
        kernel = clock(alpha, 0.125)
        laws = [initial(n, prep) for prep in (0.5, "edges", "seeded")]
        for j in (*range(n), *reversed(range(n))):
            inputs = [_table(law, j, n, 1) for law in laws]
            outputs = [kernel @ p for p in inputs]
            loss = [information(p, q, kernel)[1] for p, q in zip(inputs, outputs)]
            assert min(loss) >= -1e-15
            assert loss[1] <= 1.5 * loss[0] + 1e-14
            assert loss[2] <= 2 * loss[0] + 1e-14
            laws = [_words(q, j, n, 1) for q in outputs]


def test_trajectory_matches_blind_runner_and_accumulation_bounds():
    n, dt, r, a = 8, 0.25, 1, 0.8
    gates, endpoints = trace(n, a, r, dt, 0.5)
    for name in ("plane", "polar"):
        state = Dense(n, "seeded")
        for p, row in zip(populations(n, a, [dt, 2*dt], "seeded"), endpoints):
            step(state, a, dt, r, r, name)
            np.testing.assert_allclose(np.linalg.norm(state.dense() - np.sqrt(p)),
                                       row[name+"_ct"], atol=1e-13)
    for g in gates:
        assert g["polar_exact_fit"] <= np.sqrt(2*g["loss"]) + 1e-11
    for end in (dt, 2*dt):
        summary = summarize(gates, endpoints, end)
        tight = summary["polar_defect_sum"] + summary["peak_split_ct"]
        assert summary["peak_polar_ct"] <= tight + 1e-12
        assert tight <= summary["ct_sum_bound"] + 1e-12


def test_sampled_probe_agrees_with_dense_split_prefix():
    n, dt, r, a = 8, 0.25, 1, 0.8
    kernel = clock(a, dt/2)
    train = initial_population(n, "seeded", 32)
    law = initial(n, "seeded")
    for _ in range(4):
        advance_population(train, a, dt)
        for j in (*range(n), *reversed(range(n))):
            law = _words(kernel @ _table(law, j, n, r), j, n, r)
    p = _table(law, 0, n, r)
    result = sample(train, a, r, 8192, 81104)
    for label, value in zip(("cmi", "loss"), information(p, kernel @ p, kernel)):
        assert abs(result[label] - value) < 5 * result[label + "_se"] + 1e-12
