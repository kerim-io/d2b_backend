"""Tests for services.em.moe_ranker (mixture-of-experts logistic ranker)."""

import math

import numpy as np
import pytest

from services.em.moe_ranker import fit_moe_logistic, moe_score

N_GROUPS = 40
TRAIN_ROWS = 30
TEST_ROWS = 10
D = 4


def _synth(seed: int = 5):
    """Two planted segments with opposite weight vectors (+2*f0 vs -2*f0)."""
    rng = np.random.default_rng(seed)
    w_pos = np.array([2.0, 0.0, 0.0, 0.0])
    tr, te = ([], [], []), ([], [], [])
    segment = {}
    for g in range(N_GROUPS):
        s = g % 2
        segment[g] = s
        w = w_pos if s == 0 else -w_pos
        for bucket, n_rows in ((tr, TRAIN_ROWS), (te, TEST_ROWS)):
            Fg = rng.normal(size=(n_rows, D))
            p = 1.0 / (1.0 + np.exp(-(Fg @ w)))
            yg = (rng.random(n_rows) < p).astype(np.float64)
            bucket[0].append(Fg)
            bucket[1].append(yg)
            bucket[2].extend([g] * n_rows)
    F_tr, y_tr = np.vstack(tr[0]), np.concatenate(tr[1])
    F_te, y_te = np.vstack(te[0]), np.concatenate(te[1])
    return F_tr, y_tr, tr[2], F_te, y_te, te[2], segment


def _logloss(model, F, y, groups) -> float:
    total = 0.0
    for f_row, yy, g in zip(F, y, groups):
        p = min(max(moe_score(model, f_row, group=g), 1e-9), 1.0 - 1e-9)
        total += -(yy * math.log(p) + (1.0 - yy) * math.log(1.0 - p))
    return total / len(y)


@pytest.fixture(scope="module")
def fitted():
    F_tr, y_tr, g_tr, F_te, y_te, g_te, segment = _synth()
    model = fit_moe_logistic(F_tr, y_tr, g_tr, K=2, min_positives=50,
                             em_iters=15, seed=13)
    return model, F_tr, y_tr, g_tr, F_te, y_te, g_te, segment


def test_recovers_planted_segments_and_beats_single_logistic(fitted):
    model, F_tr, y_tr, g_tr, F_te, y_te, g_te, segment = fitted
    assert model is not None
    assert model["experts_w"].shape == (2, D)

    k_pos = int(np.argmax(model["experts_w"][:, 0]))
    k_neg = 1 - k_pos
    assert model["experts_w"][k_pos, 0] > 0.5
    assert model["experts_w"][k_neg, 0] < -0.5

    correct = 0
    for g, s in segment.items():
        k_true = k_pos if s == 0 else k_neg
        if model["resp"][g][k_true] > 0.9:
            correct += 1
    assert correct / N_GROUPS > 0.8

    single = fit_moe_logistic(F_tr, y_tr, g_tr, K=1, min_positives=50,
                              em_iters=3, seed=13)
    assert single is not None
    assert _logloss(model, F_te, y_te, g_te) < _logloss(single, F_te, y_te, g_te) - 0.05


def test_loglik_path_monotone_nondecreasing(fitted):
    model = fitted[0]
    path = model["loglik_path"]
    assert len(path) == 15
    for prev, cur in zip(path, path[1:]):
        assert cur >= prev - 1e-6


def test_thin_data_returns_none():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(100, D))
    y = np.zeros(100)
    y[:30] = 1.0
    groups = [i % 20 for i in range(100)]
    assert fit_moe_logistic(F, y, groups, K=3, min_positives=500) is None

    groups_few = [i % 4 for i in range(100)]
    assert fit_moe_logistic(F, y, groups_few, K=3, min_positives=1) is None


def test_unknown_group_scores_as_pi_mixture(fitted):
    model = fitted[0]
    rng = np.random.default_rng(21)
    f_row = rng.normal(size=D)
    z = np.clip(model["experts_w"] @ f_row + model["experts_b"], -30.0, 30.0)
    expected = float(model["pi"] @ (1.0 / (1.0 + np.exp(-z))))
    assert np.isclose(moe_score(model, f_row, group="never-seen"), expected)
    assert np.isclose(moe_score(model, f_row, group=None), expected)
