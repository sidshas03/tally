import numpy as np

from tally.routing import (
    AUTO,
    REJECT,
    REVIEW,
    CostModel,
    analytic_thresholds,
    realized_cost,
    route_analytic,
    route_fixed,
    sweep_fixed,
)

FLAT = CostModel(c_review=3, c_wrong_fixed=40, c_wrong_rate=0.0, c_miss=9)


def test_threshold_formulas():
    th = analytic_thresholds(FLAT, 100.0)
    assert np.isclose(th["t_auto"][0], 1 - 3 / 40)
    assert np.isclose(th["t_reject"][0], 3 / 9)
    assert th["review_band"][0]


def test_auto_threshold_rises_with_amount():
    th = analytic_thresholds(CostModel(), np.array([10.0, 1000.0]))
    assert th["t_auto"][1] > th["t_auto"][0]


def test_route_is_argmin_of_expected_cost():
    p = np.array([0.99, 0.5, 0.1])
    q = np.array([1.0, 1.0, 0.1])
    assert list(route_analytic(p, q, np.full(3, 50.0), FLAT)) == [AUTO, REVIEW, REJECT]


def test_weak_proposal_with_a_likely_match_is_reviewed_not_rejected():
    # top candidate probably wrong, but the record almost surely has a match somewhere
    assert route_analytic(np.array([0.1]), np.array([0.99]), np.array([20.0]), FLAT)[0] == REVIEW


def test_no_review_band_collapses_to_direct_threshold():
    cm = CostModel(c_review=8, c_wrong_fixed=10, c_wrong_rate=0.0, c_miss=10)
    p = np.linspace(0, 1, 101)
    b = route_analytic(p, p, np.full_like(p, 10.0), cm)
    assert REVIEW not in set(b)
    t = analytic_thresholds(cm, 10.0)["t_direct"][0]
    assert np.all(b[p > t + 1e-9] == AUTO) and np.all(b[p < t - 1e-9] == REJECT)


def test_sweep_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 400
    p = rng.random(n)
    q = np.maximum(p, rng.random(n))
    correct = rng.random(n) < p
    has_true = rng.random(n) < q
    amt = rng.uniform(5, 500, n)
    cm = CostModel()
    grid = np.linspace(0, 1, 21)
    r = sweep_fixed(p, q, correct, has_true, amt, cm, grid)
    brute = min(realized_cost(route_fixed(p, ta, tr, q), correct, has_true, amt, cm).sum()
                for ta in grid for tr in grid)
    assert np.isclose(r["cost"], brute)
