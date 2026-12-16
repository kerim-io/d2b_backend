"""Service-level tests for services.ml_insights over synthetic fitted models.

The raw builders mirror tests/test_integration_matching.py::_make_raw
(20 users, calibration-triggering evidence) and
tests/test_integration_recsys.py::_make_raw (15 users, 12 Basel venues)
exactly, so the fitted models here have the same learned/thin components
those suites already pin down. All ml_insights calls receive an explicit
now_ts for determinism. No DB anywhere.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import services.matching as matching
import services.ml_insights as mli
import services.recommendations as recs

# ---------------------------------------------------------------- matching raw
# (copy of tests/test_integration_matching.py::_make_raw)

NOW = datetime(2026, 7, 1, 23, 0, tzinfo=timezone.utc)
NOW_TS = NOW.timestamp()
N_USERS = 20


def _day(days_ago: int, hour: int = 20, minute: int = 0) -> datetime:
    return (NOW - timedelta(days=days_ago)).replace(hour=hour, minute=minute)


def _matching_raw() -> dict:
    checkins = []
    # users 1..10: two shared evenings at v1 -> two co-presence events per pair
    for days_ago in (10, 5):
        for uid in range(1, 11):
            checkins.append((uid, "v1", _day(days_ago, 20), _day(days_ago, 22)))
    # users 11..16: one shared evening at v2
    for uid in range(11, 17):
        checkins.append((uid, "v2", _day(7, 20), _day(7, 22)))

    follows = [
        (1, 2, _day(10, 20, 30), "accepted"),
        (2, 1, _day(10, 21, 0), None),
        (3, 4, _day(10, 20, 45), None),
        (5, 6, _day(10, 21, 15), None),
        (11, 12, _day(30, 12), None),
        (12, 11, _day(29, 12), None),
        (13, 14, _day(25, 15), None),
        (7, 15, _day(8, 9), None),
    ]

    invites = [
        (2, "accepted", 1, _day(3, 18), 100),
        (3, "declined", 1, _day(3, 18), 100),
        (4, "pending", 1, _day(3, 18), 100),
    ]
    attendees = [
        (100, 1, _day(3, 21)),
        (100, 2, _day(3, 21, 30)),
        (100, 5, _day(3, 22)),
    ]

    traits = ('{"scene_tags": ["techno", "afterhours"], "nocturnality": 0.9,'
              ' "exploration": 0.6, "initiator": 0.8}')
    ideas = ('{"follow_ideas": [{"user_id": 7, "reason": "Both close the club"}],'
             ' "venue_ideas": [{"place_id": "v2", "reason": "Your kind of bar"}]}')
    profiles = [(1, traits, ideas), (2, traits, None)]
    profiles += [(uid, None, None) for uid in range(3, N_USERS + 1)]

    return {
        "checkins": checkins,
        "follows": follows,
        "invites": invites,
        "attendees": attendees,
        "profiles": profiles,
        "now": NOW,
    }


# ---------------------------------------------------------------- recsys raw
# (copy of tests/test_integration_recsys.py::_make_raw)

BASE_LAT, BASE_LNG = 47.5596, 7.5886          # Basel
RECS_NOW = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
N_RECS_USERS = 15
N_PLACES = 12


def _recsys_raw() -> dict:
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
    for uid in range(1, N_RECS_USERS + 1):
        venues = rng.choice(N_PLACES, size=5, replace=False)
        for j, vi in enumerate(venues):
            pid = f"p{int(vi):02d}"
            lat, lng = place_coords[pid]
            ts = RECS_NOW - timedelta(days=int(3 + 4 * j + uid % 3), hours=uid)
            checkins.append((uid, pid, ts, lat, lng))

    old_checkins = [(1, "p10", 4), (2, "p11", 2)]

    bounces = [(1, "p03", RECS_NOW - timedelta(days=5)),
               (2, "p04", RECS_NOW - timedelta(days=8))]

    feed_posts = [(3, "p05", RECS_NOW - timedelta(days=2)),
                  (4, "p06", RECS_NOW - timedelta(days=9))]

    events = [(5, "p07", "feed_view", RECS_NOW - timedelta(days=1)),
              (6, "p08", "place_view", RECS_NOW - timedelta(days=3)),
              (7, "p09", "place_view", RECS_NOW - timedelta(days=4))]

    follows = [(1, 2, None), (2, 1, "accepted"), (3, 1, None),
               (4, 5, None), (5, 4, None), (6, 1, None), (7, 3, None)]

    return {
        "checkins": checkins, "old_checkins": old_checkins, "bounces": bounces,
        "feed_posts": feed_posts, "events": events, "follows": follows,
        "places": places, "now": RECS_NOW,
    }


# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def m():
    return matching._fit(_matching_raw(), recsys=None)


@pytest.fixture(scope="module")
def r():
    return recs._fit(_recsys_raw())


ALL_IDS = list(range(1, N_USERS + 1))


# ---------------------------------------------------------------- connections


def test_ranked_connections_includes_followed(m):
    ranked = mli.ranked_connections(m, 1, ALL_IDS, now_ts=NOW_TS)
    by_id = {row["user_id"]: row for row in ranked}
    assert 1 not in by_id                       # viewer excluded
    assert 2 in by_id                           # rank_people would drop this follow
    assert by_id[2]["already_follows"] is True
    assert by_id[2]["follows_back"] is True

    excluded = mli.ranked_connections(m, 1, ALL_IDS, now_ts=NOW_TS,
                                      exclude_followed=True)
    assert 2 not in {row["user_id"] for row in excluded}

    sort_keys = [(-row["p_mutual"], row["user_id"]) for row in ranked]
    assert sort_keys == sorted(sort_keys)
    for row in ranked:
        for key in ("p_out", "p_in", "p_mutual"):
            assert 0.0 <= row[key] <= 1.0
        assert row["sd_out"] > 0.0 and row["sd_in"] > 0.0


def test_ranked_connections_sort_keys(m):
    ranked = mli.ranked_connections(m, 1, ALL_IDS, now_ts=NOW_TS, sort="outgoing")
    sort_keys = [(-row["p_out"], row["user_id"]) for row in ranked]
    assert sort_keys == sorted(sort_keys)


# ---------------------------------------------------------------- pair story


def test_pair_story_matches_pair_posterior(m):
    story = mli.pair_story(m, 1, 2, now_ts=NOW_TS)
    post = matching.pair_posterior(m, 1, 2, NOW_TS)
    ab = story["a_to_b"]

    assert ab["mu"] == pytest.approx(post["mu"], abs=1e-9)
    assert ab["sd"] == pytest.approx(post["sd"], abs=1e-9)
    assert ab["p"] == pytest.approx(post["p"], abs=1e-9)
    assert ab["evidence"]["posterior_precision"] == pytest.approx(
        1.0 / post["sd"] ** 2, rel=1e-9)

    shifts = {row["event_type"]: row["mean_shift"]
              for row in ab["evidence"]["by_type"]}
    assert set(shifts) == set(post["contribs"])
    for etype, contrib in post["contribs"].items():
        assert shifts[etype] == pytest.approx(contrib, abs=1e-9)

    mp = matching.match_pair(m, 1, 2, NOW_TS)
    assert story["p_mutual"] == pytest.approx(mp["match_probability"], abs=1e-9)
    assert story["a_follows_b"] is True and story["b_follows_a"] is True


def test_pair_story_prior_decomposition(m):
    ab = mli.pair_story(m, 1, 2, now_ts=NOW_TS)["a_to_b"]
    prior = ab["prior"]
    assert [c["name"] for c in prior["components"]] == [
        "taste", "graph", "kappa", "magnetism", "idea"]
    assert prior["mu0"] == pytest.approx(
        prior["intercept_b"] + sum(c["contribution"] for c in prior["components"]),
        abs=1e-9)
    assert prior["var0"] == pytest.approx(
        matching.PRIOR_VAR + prior["magnetism_variance_widening"], abs=1e-12)
    assert prior["sd0"] == pytest.approx(math.sqrt(prior["var0"]), abs=1e-12)
    for comp in prior["components"]:
        assert comp["contribution"] == pytest.approx(
            comp["weight"] * comp["value"], abs=1e-12)

    story_17 = mli.pair_story(m, 1, 7, now_ts=NOW_TS)
    idea = next(c for c in story_17["a_to_b"]["prior"]["components"]
                if c["name"] == "idea")
    assert idea["value"] == 1.0
    assert idea["contribution"] == pytest.approx(matching.IDEA_BOOST)
    assert story_17["a_to_b"]["idea_reason"] == "Both close the club"


def test_pair_story_unknown_users_prior_only(m):
    # (18, 19): never co-present, no follows, no evidence — honest thin state.
    assert (18, 19) not in m.evidence
    story = mli.pair_story(m, 18, 19, now_ts=NOW_TS)
    ab = story["a_to_b"]
    assert ab["evidence"]["n_events"] == 0
    assert ab["evidence"]["by_type"] == []
    assert ab["evidence"]["events"] == []
    assert ab["evidence"]["events_truncated"] is False
    assert 0.0 <= ab["p"] <= 1.0
    assert ab["uncertain"] is True
    assert ab["mu"] == pytest.approx(ab["prior"]["mu0"], abs=1e-12)
    assert story["copresence_count"] == 0


# ---------------------------------------------------------------- simulate


def test_simulate_matrices(m):
    ids = [1, 2, 3, 4]
    out = mli.simulate_group(m, None, ids, now_ts=NOW_TS)
    matrix = out["matrix"]
    n = len(ids)

    for grid in (matrix["directed_p"], matrix["mutual_p"], matrix["uncertain"]):
        assert len(grid) == n and all(len(row) == n for row in grid)
        assert all(grid[i][i] is None for i in range(n))
    assert all(matrix["already_follows"][i][i] is False for i in range(n))

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            assert matrix["mutual_p"][i][j] == matrix["mutual_p"][j][i]
            assert matrix["mutual_p"][i][j] == pytest.approx(
                matrix["directed_p"][i][j] * matrix["directed_p"][j][i], abs=2e-4)
            assert matrix["already_follows"][i][j] == (
                ids[j] in m.following.get(ids[i], set()))

    expected = sum(
        matching.pair_posterior(m, ids[i], ids[j], NOW_TS)["p"]
        for i in range(n) for j in range(n)
        if i != j and not matrix["already_follows"][i][j]
    )
    assert out["expected_new_follows"] == pytest.approx(expected, abs=1e-3)
    assert out["existing_edges"] == sum(
        row.count(True) for row in matrix["already_follows"])

    mutuals = [p["p_mutual"] for p in out["pairs"]]
    assert mutuals == sorted(mutuals, reverse=True)
    assert len(out["pairs"]) == n * (n - 1) // 2
    for pair in out["pairs"]:
        assert pair["reasons"]
        assert all(isinstance(reason, str) and reason for reason in pair["reasons"])


def test_simulate_group_venue_none(m):
    out = mli.simulate_group(m, None, [1, 2, 3], now_ts=NOW_TS)
    assert out["venue"] is None


# ---------------------------------------------------------------- venue score


def test_score_user_venue_matches_recommend(r):
    suggestions = recs.recommend_for_user(r, 1, limit=5)
    assert suggestions
    top = suggestions[0]
    scored = mli.score_user_venue(r, 1, top["place_id"])
    assert scored is not None
    assert scored["in_model"] is True
    assert scored["score"] == pytest.approx(top["score"], abs=1e-5)
    assert (scored["score_std"] is None) == (top["score_std"] is None)
    if scored["score_std"] is not None:
        assert scored["score_std"] == pytest.approx(top["score_std"], abs=1e-4)
    assert scored["reasons"] == top["reasons"]

    assert mli.score_user_venue(r, 1, "nope") is None


# ---------------------------------------------------------------- status


def test_matching_status_shape(m):
    status = mli.matching_status(m)
    # this raw calibrates (>=30 evidenced pairs — pinned by the integration suite)
    assert status["weights"]["learned"] is not None
    assert status["weights"]["active"] == "learned"
    assert status["calibration"]["active"] is True

    rows = status["evidence_table"]
    assert {row["event_type"] for row in rows} == set(matching.EVIDENCE)
    for row in rows:
        assert math.isfinite(row["default_y"]) and math.isfinite(row["default_sigma"])
        assert row["learned_y"] is not None and math.isfinite(row["learned_y"])
        assert row["learned_sigma"] is not None and math.isfinite(row["learned_sigma"])
        assert row["event_count"] >= 0
    counts = {row["event_type"]: row["event_count"] for row in rows}
    assert counts["follow_at_venue"] > 0

    assert status["intercept"]["default"] == m.b
    assert status["intercept"]["learned"] == m.cal_b
    assert status["counts"]["evidenced_pairs"] == len(m.evidence)
    assert status["ttl_seconds"] == matching.MODEL_TTL_SECONDS


def test_matching_status_uncalibrated(monkeypatch):
    monkeypatch.setattr(matching, "USE_EM_CALIBRATION", False)
    m_plain = matching._fit(_matching_raw(), recsys=None)
    status = mli.matching_status(m_plain)
    assert status["weights"]["learned"] is None
    assert status["weights"]["active"] == "default"
    assert status["calibration"]["active"] is False
    assert status["intercept"]["learned"] is None
    for row in status["evidence_table"]:
        assert row["learned_y"] is None and row["learned_sigma"] is None


def test_recsys_status_shape(r):
    status = mli.recsys_status(r)
    assert status["counts"]["users"] == len(r.user_index)
    assert status["counts"]["venues"] == len(r.venue_ids)
    assert status["counts"]["interactions"] == r.n_interactions
    assert status["ranker"]["feature_names"] == mli.FEATURE_NAMES
    assert len(mli.FEATURE_NAMES) == recs.N_FEATURES == 8
    assert len(status["ranker"]["weights"]) == 8
    assert all(math.isfinite(v) for v in status["ranker"]["weights"].values())
    assert status["ranker"]["moe"] is None          # thin data, pinned upstream
    assert status["metrics"] == r.metrics
    # _fit-built models persist the signal weights used for the interaction matrix
    assert status["signal_weights"] is not None
    assert set(status["signal_weights"]["weights"]) == set(recs.SIGNAL_DEFAULTS)
    # models without the fitted attribute (bare/_fit_core-built) stay honest: null
    bare = recs.RecommendationModel()
    assert mli.recsys_status(bare)["signal_weights"] is None


# ---------------------------------------------------------------- per-user


def test_user_insights(m, r):
    out = mli.user_insights(m, r, 1, suggestion_limit=10)

    match_block = out["matching"]
    assert match_block["in_model"] is True
    assert match_block["magnetism"] == {"z": m.magnetism_z[1],
                                        "variance": m.magnetism_var[1]}
    assert match_block["traits"] == m.traits[1]
    assert any(idea["user_id"] == 7 and idea["reason"] == "Both close the club"
               for idea in match_block["follow_ideas"])
    assert any(idea["place_id"] == "v2" for idea in match_block["venue_ideas"])
    assert match_block["following_count"] == len(m.following.get(1, set()))

    recs_block = out["recsys"]
    assert recs_block["in_model"] is True
    assert recs_block["location_modes"] == r.location_modes[1]
    assert recs_block["centroid"] == {"lat": r.centroids[1][0],
                                      "lng": r.centroids[1][1]}
    expected = recs.recommend_for_user(r, 1, limit=10)
    assert ([s["place_id"] for s in recs_block["suggestions"]]
            == [s["place_id"] for s in expected])
