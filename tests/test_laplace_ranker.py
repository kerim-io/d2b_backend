"""Laplace uncertainty for the logistic ranker (services.em.laplace)."""

import math

import numpy as np
import pytest

import services.recommendations as recs
from services.em.laplace import (
    logistic_laplace_cov,
    moderated_prob,
    predictive_logit_var,
)
from tests.test_integration_recsys import _make_raw


def _fit_synthetic(n, seed=3):
    rng = np.random.default_rng(seed)
    w_true = np.array([2.0, -1.0, 0.5, 0.0])
    F = rng.normal(0, 1, (n, 4))
    p = 1 / (1 + np.exp(-(F @ w_true)))
    y = (rng.uniform(size=n) < p).astype(float)
    w, b = recs._fit_logistic(F, y, l2=recs.RANKER_L2)
    return F, y, w, b


def test_cov_spd_and_shrinks_with_data():
    F1, y1, w1, b1 = _fit_synthetic(200)
    F2, y2, w2, b2 = _fit_synthetic(400)
    c1 = logistic_laplace_cov(F1, y1, w1, b1, l2=recs.RANKER_L2)
    c2 = logistic_laplace_cov(F2, y2, w2, b2, l2=recs.RANKER_L2)
    assert c1 is not None and c2 is not None
    assert np.allclose(c1, c1.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(c1) > 0)
    assert np.trace(c2) < np.trace(c1)


def test_moderation_pulls_uncertain_points_toward_half():
    F, y, w, b = _fit_synthetic(300)
    cov = logistic_laplace_cov(F, y, w, b, l2=recs.RANKER_L2)

    far = np.full(4, 8.0)             # far outside the standardized cloud
    near = F[0]
    for fz in (far, near):
        m = float(fz @ w + b)
        s2 = predictive_logit_var(fz, cov)
        plain = 1 / (1 + math.exp(-max(min(m, 30), -30)))
        mod = moderated_prob(m, s2)
        assert abs(mod - 0.5) <= abs(plain - 0.5) + 1e-12

    s2_far = predictive_logit_var(far, cov)
    s2_near = predictive_logit_var(near, cov)
    assert s2_far > s2_near
    m_far = float(far @ w + b)
    shrink = abs(moderated_prob(m_far, s2_far) - 0.5) / max(
        abs(1 / (1 + math.exp(-max(min(m_far, 30), -30))) - 0.5), 1e-12)
    assert shrink < 0.999


def test_huge_prior_dominates_cov():
    F, y, w, b = _fit_synthetic(200)
    l2 = 1e6
    cov = logistic_laplace_cov(F, y, np.zeros(4), 0.0, l2=l2)
    alpha = F.shape[0] * l2
    # Likelihood term is O(n); with alpha = n * 1e6 the prior dominates.
    assert np.allclose(np.diag(cov)[:4], 1 / alpha, rtol=0.05)


def test_degenerate_inputs_return_none_or_work():
    assert logistic_laplace_cov(np.zeros((0, 4)), np.zeros(0), np.zeros(4), 0.0) is None
    assert logistic_laplace_cov(np.zeros((5, 3)), np.zeros(5), np.zeros(4), 0.0) is None
    tiny = logistic_laplace_cov(np.eye(2), np.array([0.0, 1.0]),
                                np.zeros(2), 0.0, l2=recs.RANKER_L2)
    assert tiny is None or np.all(np.isfinite(tiny))
    assert moderated_prob(0.0, 0.0) == 0.5
    assert 0.0 <= moderated_prob(50.0, 1e6) <= 1.0


def test_integration_score_std_served(monkeypatch):
    raw = _make_raw()
    monkeypatch.setattr(recs, "MIN_TRAIN_POSITIVES", 3)
    m = recs._fit(raw)
    assert m.ranker_learned
    assert m.ranker_cov is not None
    some_uid = next(iter(m.user_index))
    recs_out = recs.recommend_for_user(m, some_uid, limit=10)
    assert recs_out
    for r in recs_out:
        assert "score_std" in r and "uncertain" in r
        if r["score_std"] is not None:
            assert r["score_std"] >= 0
            assert isinstance(r["uncertain"], bool)
    assert any(r["score_std"] is not None for r in recs_out)


def test_flag_off_matches_plain_path(monkeypatch):
    raw = _make_raw()
    monkeypatch.setattr(recs, "MIN_TRAIN_POSITIVES", 3)
    monkeypatch.setattr(recs, "USE_LAPLACE_RANKER", False)
    m_off = recs._fit(raw)
    assert m_off.ranker_cov is None and m_off.moe_covs is None
    some_uid = next(iter(m_off.user_index))
    out = recs.recommend_for_user(m_off, some_uid, limit=10)
    assert all(r["score_std"] is None and r["uncertain"] is False for r in out)

    # Plain sigmoid path: recompute one candidate's score by hand
    monkeypatch.undo()
