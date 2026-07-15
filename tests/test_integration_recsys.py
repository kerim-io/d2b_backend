"""End-to-end tests for the EM-integrated recommendation pipeline.

Builds a synthetic `raw` dict shaped exactly like _load_raw's return and
checks that _fit / recommend_for_user work with every EM flag on, and that
each flag forced off still yields a working pipeline (fallback parity).
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import services.recommendations as recs

FLAGS = [
    "USE_LEARNED_SIGNAL_WEIGHTS",
    "USE_LOCATION_MODES",
    "USE_EXPOMF",
    "USE_MOE_RANKER",
]

BASE_LAT, BASE_LNG = 47.5596, 7.5886          # Basel
NOW = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)

N_USERS = 15
N_PLACES = 12


def _make_raw() -> dict:
    rng = np.random.default_rng(3)

    type_pool = ['["bar", "point_of_interest"]',
                 '["restaurant", "establishment"]',
                 '["cafe"]',
                 '["night_club", "bar"]']
    places, place_coords = [], {}
    for i in range(N_PLACES):
        pid = f"p{i:02d}"
        lat = BASE_LAT + 0.01 * float(rng.normal())
        lng = BASE_LNG + 0.01 * float(rng.normal())
        place_coords[pid] = (lat, lng)
        places.append((i + 1, pid, f"Venue {i}", f"{i} Teststrasse",
                       lat, lng, type_pool[i % len(type_pool)], i))

    checkins = []
    for uid in range(1, N_USERS + 1):
        venues = rng.choice(N_PLACES, size=5, replace=False)
        for j, vi in enumerate(venues):
            pid = f"p{int(vi):02d}"
            lat, lng = place_coords[pid]
            ts = NOW - timedelta(days=int(3 + 4 * j + uid % 3), hours=uid)
            checkins.append((uid, pid, ts, lat, lng))

    old_checkins = [(1, "p10", 4), (2, "p11", 2)]

    bounces = [(1, "p03", NOW - timedelta(days=5)),
               (2, "p04", NOW - timedelta(days=8))]

    feed_posts = [(3, "p05", NOW - timedelta(days=2)),
                  (4, "p06", NOW - timedelta(days=9))]

    events = [(5, "p07", "feed_view", NOW - timedelta(days=1)),
              (6, "p08", "place_view", NOW - timedelta(days=3)),
              (7, "p09", "place_view", NOW - timedelta(days=4))]

    follows = [(1, 2, None), (2, 1, "accepted"), (3, 1, None),
               (4, 5, None), (5, 4, None), (6, 1, None), (7, 3, None)]

    return {
        "checkins": checkins, "old_checkins": old_checkins, "bounces": bounces,
        "feed_posts": feed_posts, "events": events, "follows": follows,
        "places": places, "now": NOW,
    }


def _set_flags(monkeypatch, **overrides):
    for flag in FLAGS:
        monkeypatch.setattr(recs, flag, overrides.get(flag, True))


def _assert_well_formed(suggestions, m):
    assert isinstance(suggestions, list) and suggestions
    keys = {"place_id", "places_fk_id", "name", "address", "latitude",
            "longitude", "distance_m", "score", "reasons", "friend_count"}
    for s in suggestions:
        assert keys <= set(s)
        assert s["place_id"] in m.venue_index
        assert 0.0 <= s["score"] <= 1.0
        assert isinstance(s["reasons"], list) and s["reasons"]
        assert all(isinstance(r, str) for r in s["reasons"])
        assert s["friend_count"] >= 0


def test_fit_all_flags_on(monkeypatch):
    _set_flags(monkeypatch)
    m = recs._fit(_make_raw())
    assert isinstance(m, recs.RecommendationModel)
    assert len(m.venue_ids) == N_PLACES
    assert m.X.shape[0] >= N_USERS and m.X.shape[0] == m.G.shape[0]
    assert m.Y.shape == (N_PLACES, m.X.shape[1])
    assert np.isfinite(m.X).all() and np.isfinite(m.Y).all()
    # Every check-in user gets GMM modes and its centroid is the primary mode
    assert set(m.location_modes) == set(range(1, N_USERS + 1))
    for uid, modes in m.location_modes.items():
        assert m.centroids[uid] == recs.primary_origin(modes)
        assert abs(sum(md["share"] for md in modes) - 1.0) < 1e-9
    # MoE needs >=500 positives — thin data must leave the fallback in place
    assert m.moe is None


def test_recommendations_well_formed(monkeypatch):
    _set_flags(monkeypatch)
    m = recs._fit(_make_raw())
    suggestions = recs.recommend_for_user(m, 1, limit=5)
    assert len(suggestions) <= 5
    _assert_well_formed(suggestions, m)
    scores = [s["score"] for s in suggestions]
    assert scores == sorted(scores, reverse=True)
    # user 1 has a centroid, so every surviving venue is inside the geo cutoff
    for s in suggestions:
        assert s["distance_m"] is not None
        assert s["distance_m"] <= recs.MAX_SUGGESTION_RADIUS_M


def test_guards_survive_em_exceptions(monkeypatch):
    _set_flags(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic EM failure")

    for fn in ("learn_signal_weights", "fit_location_modes",
               "fit_expomf", "fit_moe_logistic"):
        monkeypatch.setattr(recs, fn, boom)
    m = recs._fit(_make_raw())
    assert isinstance(m, recs.RecommendationModel)
    assert m.location_modes == {} and m.moe is None
    assert set(m.centroids) >= set(range(1, N_USERS + 1))
    assert np.isfinite(m.X).all() and m.X.any()
    _assert_well_formed(recs.recommend_for_user(m, 1, limit=5), m)


@pytest.mark.parametrize("off_flag", FLAGS + ["ALL"])
def test_fallback_parity_each_flag_off(monkeypatch, off_flag):
    overrides = {f: False for f in FLAGS} if off_flag == "ALL" else {off_flag: False}
    _set_flags(monkeypatch, **overrides)
    m = recs._fit(_make_raw())
    assert isinstance(m, recs.RecommendationModel)
    if overrides.get("USE_LOCATION_MODES") is False:
        assert m.location_modes == {}
    assert set(m.centroids) >= set(range(1, N_USERS + 1))
    suggestions = recs.recommend_for_user(m, 1, limit=5)
    _assert_well_formed(suggestions, m)
