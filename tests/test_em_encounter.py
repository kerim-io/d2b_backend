"""Tests for services.em.encounter (supervised co-presence model).

Synthetic planted world: two cities ~180 km apart, each holding two cliques
of 10 users. Clique members favor the same two venues on the same nights, so
they accumulate shared venue mass, co-presence history, ties and nearby
location modes — and keep co-occurring in the future. Cross-clique pairs in
the same city overlap rarely; cross-city pairs never share a venue and are
not even candidates. Trained on days 0-60 with labels from days 60-90;
evaluated on features from days 0-90 with labels from days 90-120.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from services.em.encounter import (
    MODE_DISTANCE_DEFAULT_M,
    P_MAX,
    P_MIN,
    build_training_set,
    encounter_features,
    encounter_probability,
    fit_encounter,
)

DAY = 86400.0
T0 = 1_700_000_000.0
N_PER_CLIQUE = 10
CITY_COORD = {0: (40.00, 29.00), 1: (41.50, 30.50)}   # ~180 km apart


def _haversine_m(lat1, lng1, lat2, lng2):
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _rank_auc(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    pos = scores[labels > 0]
    neg = scores[labels <= 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    greater = (pos[:, None] > neg[None, :]).sum()
    equal = (pos[:, None] == neg[None, :]).sum()
    return (greater + 0.5 * equal) / (pos.size * neg.size)


def _clique(uid):
    return uid // N_PER_CLIQUE


def _city(uid):
    return _clique(uid) // 2


def _make_world(seed=13, n_days=120):
    """Check-in rows for 4 cliques x 10 users over n_days nights."""
    rng = np.random.default_rng(seed)
    venues = {c: [f"v{c}_{k}" for k in range(8)] for c in (0, 1)}
    favorites = {
        q: venues[q // 2][3 * (q % 2): 3 * (q % 2) + 2] for q in range(4)
    }
    rows = []
    for d in range(n_days):
        for uid in range(4 * N_PER_CLIQUE):
            if rng.random() >= 0.55:
                continue
            q = _clique(uid)
            if rng.random() < 0.8:
                pid = favorites[q][int(rng.integers(0, 2))]
            else:
                pid = venues[_city(uid)][int(rng.integers(0, 8))]
            start = T0 + d * DAY + 21 * 3600 + float(rng.normal(0, 2400))
            rows.append((uid, pid, start, start + 7200 + float(rng.uniform(0, 3600))))
    return rows


def _make_feature_fn(seed=5):
    """Pre-split pair context: modes near the user's city, mutual ties and
    high graph similarity inside a clique."""
    rng = np.random.default_rng(seed)
    mode = {
        uid: (
            CITY_COORD[_city(uid)][0] + float(rng.normal(0, 0.01)),
            CITY_COORD[_city(uid)][1] + float(rng.normal(0, 0.01)),
        )
        for uid in range(4 * N_PER_CLIQUE)
    }

    def fn(i, j, shared_venue_mass, copresence_history_count):
        d = _haversine_m(*mode[i], *mode[j])
        same_clique = _clique(i) == _clique(j)
        tie = 1.0 if same_clique else 0.0
        sim = 0.8 if same_clique else (0.1 if _city(i) == _city(j) else 0.0)
        return encounter_features(
            shared_venue_mass, d, tie, sim, copresence_history_count
        )

    return fn


@pytest.fixture(scope="module")
def world():
    return _make_world()


@pytest.fixture(scope="module")
def fitted(world):
    fn = _make_feature_fn()
    feats, labels = build_training_set(world, T0 + 60 * DAY, fn, horizon_days=30)
    model = fit_encounter(feats, labels)
    return model, fn


# ---------------------------------------------------------------- planted world


def test_fit_returns_model_with_expected_keys(fitted):
    model, _ = fitted
    assert model is not None
    for key in ("w", "b", "feat_mean", "feat_std", "auc_train", "n_pos", "n"):
        assert key in model
    assert model["n_pos"] >= 30
    assert model["n"] > model["n_pos"]
    assert model["w"].shape == (5,)
    assert 0.5 <= model["auc_train"] <= 1.0


def test_heldout_auc_beats_075(world, fitted):
    model, fn = fitted
    feats, labels = build_training_set(world, T0 + 90 * DAY, fn, horizon_days=30)
    assert sum(labels) >= 30
    assert sum(labels) < len(labels)
    scores = [encounter_probability(model, f) for f in feats]
    assert _rank_auc(scores, labels) > 0.75


def test_planted_pairs_outrank_disjoint(world, fitted):
    """Same-clique pairs (shared venues + close modes + history) must score
    above same-city cross-clique pairs on average."""
    model, fn = fitted
    recorded = []

    def recording_fn(i, j, mass, copre):
        f = fn(i, j, mass, copre)
        recorded.append((i, j, f))
        return f

    build_training_set(world, T0 + 90 * DAY, recording_fn, horizon_days=30)
    same = [encounter_probability(model, f)
            for i, j, f in recorded if _clique(i) == _clique(j)]
    cross = [encounter_probability(model, f)
             for i, j, f in recorded if _clique(i) != _clique(j)]
    assert same and cross
    assert np.mean(same) > np.mean(cross) + 0.1


def test_cross_city_pairs_are_not_candidates(world):
    """No shared venue and no tie -> outside the candidate set entirely."""
    seen_pairs = []

    def recording_fn(i, j, mass, copre):
        seen_pairs.append((i, j))
        return encounter_features(mass, None, 0.0, None, copre)

    build_training_set(world, T0 + 60 * DAY, recording_fn, horizon_days=30)
    assert seen_pairs
    assert all(_city(i) == _city(j) for i, j in seen_pairs)


def test_objective_path_decreases(fitted):
    model, _ = fitted
    path = model["objective_path"]
    assert len(path) >= 2
    assert path[-1] < path[0]
    assert np.all(np.diff(path) <= 1e-8)   # small-step GD stays monotone


# ---------------------------------------------------------------- API contracts


def test_probability_clipping_respected():
    up = {"w": np.array([50.0, 0, 0, 0, 50.0]), "b": 0.0,
          "feat_mean": np.zeros(5), "feat_std": np.ones(5)}
    down = {"w": np.array([-50.0, 0, 0, 0, -50.0]), "b": 0.0,
            "feat_mean": np.zeros(5), "feat_std": np.ones(5)}
    hot = encounter_features(1e6, 10.0, 1.5, 1.0, 500)
    assert encounter_probability(up, hot) == P_MAX
    assert encounter_probability(down, hot) == P_MIN


def test_too_few_positives_returns_none():
    rng = np.random.default_rng(3)
    feats = [encounter_features(rng.uniform(0, 5), rng.uniform(100, 5000),
                                0.0, 0.0, rng.integers(0, 4))
             for _ in range(150)]
    labels = [1.0] * 29 + [0.0] * 121
    assert fit_encounter(feats, labels) is None


def test_all_positive_returns_none():
    feats = [encounter_features(1.0, 100.0, 1.0, 0.5, 2) for _ in range(60)]
    assert fit_encounter(feats, [1.0] * 60) is None


def test_empty_input_returns_none():
    assert fit_encounter([], []) is None


def test_missing_inputs_do_not_raise():
    f = encounter_features(0.0, None, 0.0, None, 0)
    assert f.shape == (5,)
    assert np.all(np.isfinite(f))
    assert f[1] == pytest.approx(math.log1p(MODE_DISTANCE_DEFAULT_M))
    assert f[3] == 0.0
    g = encounter_features(None, float("nan"), None, float("nan"), None)
    assert np.all(np.isfinite(g))
    assert g[1] == pytest.approx(math.log1p(MODE_DISTANCE_DEFAULT_M))


def test_feature_transforms_are_the_documented_ones():
    f = encounter_features(3.0, 1000.0, 1.5, -2.0, 7)
    assert f[0] == pytest.approx(math.log1p(3.0))
    assert f[1] == pytest.approx(math.log1p(1000.0))
    assert f[2] == 1.5
    assert f[3] == -1.0            # cosine clipped into [-1, 1]
    assert f[4] == pytest.approx(math.log1p(7))


# ---------------------------------------------------------------- time-split honesty


def _leak_world():
    """Pair (1,2): five PRE-split co-presences, nothing after -> label 0.
    Pair (3,4): shared venue pre-split but never overlapping, then five
    POST-split co-presences -> label 1, yet its history features must read 0.
    Pair (5,6): co-present only AFTER the horizon ends -> label 0."""
    S = T0 + 60 * DAY
    rows = []
    for k in range(5):
        t = S - (k + 2) * DAY
        rows += [(1, "vA", t, t + 7200), (2, "vA", t + 600, t + 7800)]
    rows += [(3, "vB", S - 10 * DAY, S - 10 * DAY + 3600),
             (4, "vB", S - 9 * DAY, S - 9 * DAY + 3600)]
    for k in range(5):
        t = S + (k + 1) * DAY
        rows += [(3, "vB", t, t + 7200), (4, "vB", t + 600, t + 7800)]
    rows += [(5, "vC", S - 5 * DAY, S - 5 * DAY + 3600),
             (6, "vC", S - 4 * DAY, S - 4 * DAY + 3600)]
    t = S + 35 * DAY   # beyond the 30-day horizon
    rows += [(5, "vC", t, t + 7200), (6, "vC", t + 300, t + 7500)]
    return rows, S


def test_time_split_builder_never_leaks_future_into_features():
    rows, S = _leak_world()
    recorded = {}

    def fn(i, j, mass, copre):
        recorded[(i, j)] = (mass, copre)
        return encounter_features(mass, 1000.0, 0.0, 0.0, copre)

    feats, labels = build_training_set(rows, S, fn, horizon_days=30)
    by_pair = dict(zip(sorted(recorded), zip(feats, labels)))
    assert set(recorded) == {(1, 2), (3, 4), (5, 6)}

    # (3,4) meet ONLY after the split: label 1, but zero history features.
    assert recorded[(3, 4)][1] == 0
    assert by_pair[(3, 4)][1] == 1.0
    # (1,2) met five times before the split, never after: label 0.
    assert recorded[(1, 2)][1] == 5
    assert by_pair[(1, 2)][1] == 0.0
    # (5,6) meet only after the horizon closes: label 0.
    assert recorded[(5, 6)][1] == 0
    assert by_pair[(5, 6)][1] == 0.0

    # THE FLIP TEST: under any model that scores co-presence history
    # positively, (1,2) must outrank (3,4). Had the builder leaked the five
    # post-split events into (3,4)'s history count (equal history, larger
    # mass), the ranking would flip.
    monotone = {"w": np.array([1.0, 0.0, 0.0, 0.0, 1.0]), "b": -2.0,
                "feat_mean": np.zeros(5), "feat_std": np.ones(5)}
    p_12 = encounter_probability(monotone, by_pair[(1, 2)][0])
    p_34 = encounter_probability(monotone, by_pair[(3, 4)][0])
    assert p_12 > p_34
    # ...and the leak scenario really would flip it: recompute (3,4) as if
    # the post-split events had leaked in.
    leaked_34 = encounter_features(
        recorded[(3, 4)][0] + 5.0, 1000.0, 0.0, 0.0, recorded[(3, 4)][1] + 5
    )
    assert encounter_probability(monotone, leaked_34) > p_12


def test_pre_split_interval_clipped_at_split():
    """An interval straddling the split only counts co-presence it had
    accrued BEFORE the split: 10 min pre-split overlap is not >= 15 min."""
    S = T0
    rows = [
        (1, "vA", S - 600, S + 7200),        # enters 10 min before the split
        (2, "vA", S - 7200, S + 7200),
    ]
    recorded = {}

    def fn(i, j, mass, copre):
        recorded[(i, j)] = copre
        return encounter_features(mass, None, 0.0, None, copre)

    feats, labels = build_training_set(rows, S, fn, horizon_days=30)
    assert recorded == {(1, 2): 0}          # candidate via shared mass, no history
    assert labels == [1.0]                  # but genuinely co-present post-split


def test_ties_extend_candidates_and_datetimes_coerce():
    base = datetime(2026, 3, 1, 21, 0, tzinfo=timezone.utc)
    split = base + timedelta(days=1)
    rows = [
        (1, "vA", base + timedelta(days=3), base + timedelta(days=3, hours=2)),
        (2, "vA", base + timedelta(days=3, minutes=20),
         base + timedelta(days=3, hours=2)),
    ]
    recorded = []

    def fn(i, j, mass, copre):
        recorded.append((i, j, mass, copre))
        return encounter_features(mass, None, 0.0, None, copre)

    feats, labels = build_training_set(
        rows, split, fn, horizon_days=30, ties={1: {2: 1.0}, 9: {10: 0.35}}
    )
    # no pre-split check-ins at all: both pairs are candidates via ties only
    assert [(i, j) for i, j, _, _ in recorded] == [(1, 2), (9, 10)]
    assert all(m == 0.0 and c == 0 for _, _, m, c in recorded)
    assert labels == [1.0, 0.0]             # datetime rows labeled correctly


def test_feature_fn_returning_none_skips_pair():
    rows, S = _leak_world()

    def fn(i, j, mass, copre):
        if (i, j) == (1, 2):
            return None
        return encounter_features(mass, None, 0.0, None, copre)

    feats, labels = build_training_set(rows, S, fn, horizon_days=30)
    assert len(feats) == len(labels) == 2
