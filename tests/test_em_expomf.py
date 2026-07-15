"""Tests for services.em.expomf (exposure-aware weighted MF)."""

import numpy as np

from services.em.expomf import fit_expomf
from services.recommendations import _als_implicit

USERS_MASKED_A = list(range(0, 10))      # block-A users never exposed to 5..9
ITEMS_HIDDEN_A = list(range(5, 10))      # liked-but-unexposed
ITEMS_OBSERVED_A = list(range(0, 5))
ITEMS_NEG_A = list(range(10, 20))        # block-B items: true negatives


def _planted_masked_r() -> np.ndarray:
    """2 user-blocks x 2 item-blocks; half of each block's users never see
    the second half of their own block's items (exposure mask)."""
    rng = np.random.default_rng(0)
    n_users, n_items = 40, 20
    R = np.zeros((n_users, n_items))
    for u in range(n_users):
        if u < 20:
            liked, hidden = range(0, 10), set(range(5, 10)) if u < 10 else set()
        else:
            liked, hidden = range(10, 20), set(range(15, 20)) if u < 30 else set()
        for i in liked:
            if i not in hidden:
                R[u, i] = 1.0 + rng.random()
    return R


def _margin(X: np.ndarray, Y: np.ndarray) -> float:
    """Mean score of hidden positives vs true negatives, in units of the
    observed-positive-vs-negative gap (scale-free across models)."""
    S = X @ Y.T
    hid = S[np.ix_(USERS_MASKED_A, ITEMS_HIDDEN_A)].mean()
    obs = S[np.ix_(USERS_MASKED_A, ITEMS_OBSERVED_A)].mean()
    neg = S[np.ix_(USERS_MASKED_A, ITEMS_NEG_A)].mean()
    return (hid - neg) / max(obs - neg, 1e-9)


def test_recovers_liked_but_unexposed_better_than_als():
    R = _planted_masked_r()
    Xe, Ye, P, diag = fit_expomf(R, factors=3, alpha=10.0, reg=0.5, iters=12, seed=7)
    Xa, Ya = _als_implicit(R, factors=3, alpha=10.0, reg=0.5, iters=12, seed=7)
    m_expo, m_als = _margin(Xe, Ye), _margin(Xa, Ya)
    assert m_expo > m_als + 0.1
    assert m_expo > 0.5
    assert np.all(P[R > 0] == 1.0)


def test_exposure_posterior_properties():
    rng = np.random.default_rng(1)
    n_users, n_items = 30, 10
    R = np.zeros((n_users, n_items))
    for u in range(1, n_users):            # user 0 has no interactions at all
        R[u, 0] = 1.0
        if rng.random() < 0.4:
            R[u, int(rng.integers(2, n_items))] = 1.0
    mu_prior = np.full(n_items, 0.2)
    mu_prior[0] = 0.9                       # popular: plausibly exposed
    mu_prior[1] = 0.05                      # obscure: probably never exposed
    X, Y, P, diag = fit_expomf(R, factors=4, iters=8, mu_prior=mu_prior, seed=3)
    assert np.all(P[R > 0] == 1.0)
    assert np.all((P >= 0.0) & (P <= 1.0))
    assert P[0, 0] > P[0, 1]


def test_objective_path_monotone_non_increasing():
    rng = np.random.default_rng(2)
    R = (rng.random((25, 15)) < 0.2) * rng.random((25, 15))
    for mu_prior in (None, np.full(15, 0.3)):
        X, Y, P, diag = fit_expomf(R, factors=6, iters=12, mu_prior=mu_prior, seed=5)
        path = diag["objective_path"]
        assert len(path) == 12
        assert np.all(np.diff(path) <= 1e-9)
    # Config where the raw weighted SSE is known to oscillate: the EM
    # objective must still descend.
    X, Y, P, diag = fit_expomf(_planted_masked_r(), factors=2, alpha=10.0,
                               reg=0.1, iters=12, lam_y=4.0, seed=7)
    assert np.all(np.diff(diag["objective_path"]) <= 1e-9)


def test_degenerate_inputs_do_not_raise():
    X, Y, P, diag = fit_expomf(np.zeros((0, 0)))
    assert P.shape == (0, 0) and diag["objective_path"] == []

    X, Y, P, diag = fit_expomf(np.zeros((0, 5)))
    assert X.shape[0] == 0 and Y.shape[0] == 5 and P.shape == (0, 5)

    X, Y, P, diag = fit_expomf(np.zeros((4, 0)))
    assert X.shape[0] == 4 and Y.shape[0] == 0 and P.shape == (4, 0)

    X, Y, P, diag = fit_expomf(np.array([[1.0, 0.0, 2.0]]), factors=32, iters=4)
    assert X.shape == (1, 2) and Y.shape == (3, 2) and P.shape == (1, 3)
    assert P[0, 0] == 1.0 and P[0, 2] == 1.0 and 0.0 <= P[0, 1] <= 1.0

    X, Y, P, diag = fit_expomf(np.zeros((3, 4)), iters=3)
    assert P.shape == (3, 4) and np.all((P >= 0.0) & (P <= 1.0))
    assert np.all(np.diff(diag["objective_path"]) <= 1e-9)
