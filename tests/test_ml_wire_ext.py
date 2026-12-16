"""Wire-through tests for the encounter / visit-propensity admin surface
(services.ml_insights additions consumed by api/routes/admin_api/ml.py).

Real fitted models only: the rich clique world reused from
test_integration_engine_ext is dense enough for the encounter fit to clear
its 30-positive threshold and for the propensity fit to build per-pair
posteriors; the small matching raw from test_ml_insights stays honestly
thin (encounter=None), covering every null-model path. No DB anywhere.
"""

import math
from datetime import timedelta

import pytest

import services.matching as matching
import services.ml_insights as mli
import services.recommendations as recs

from test_integration_engine_ext import (
    CONNECT_KEYS,
    NOW,
    VENUES,
    _make_history,
    _make_rich_matching_raw,
    _make_rich_recsys_raw,
)
from test_ml_insights import NOW_TS as THIN_NOW_TS
from test_ml_insights import _matching_raw

N_RICH_USERS = 40
RICH_IDS = list(range(1, N_RICH_USERS + 1))


@pytest.fixture(scope="module")
def rich():
    """(matching_model, recsys_model) with encounter + propensity fitted."""
    history = _make_history()
    rec = recs._fit(_make_rich_recsys_raw(history))
    m = matching._fit(_make_rich_matching_raw(history), recsys=rec)
    assert m.encounter is not None            # pinned by the engine-ext suite
    assert rec.propensity is not None
    return m, rec


@pytest.fixture(scope="module")
def thin_m():
    """Thin world: encounter honestly None (pinned by the engine-ext suite)."""
    m = matching._fit(_matching_raw(), recsys=None)
    assert m.encounter is None
    return m


# ------------------------------------------------------------ connections


def test_connections_gain_p_meet_and_p_connect(rich):
    m, rec = rich
    ranked = mli.ranked_connections(m, 1, RICH_IDS, recsys=rec)
    assert ranked
    by_id = {row["user_id"]: row for row in ranked}
    for row in ranked:
        assert "p_meet" in row and "p_connect" in row
        assert (row["p_meet"] is None) == (row["p_connect"] is None)
        if row["p_meet"] is not None:
            assert 0.0 <= row["p_meet"] <= 1.0
            assert 0.0 <= row["p_connect"] <= 1.0
            assert math.isfinite(row["p_meet"]) and math.isfinite(row["p_connect"])

    # same-clique co-present pair is on-candidate: real numbers served
    assert by_id[2]["p_connect"] is not None

    # p_connect is the composed directed probability: it can never fall
    # below the remote-only channel, nor below the meet-and-follow channel.
    conn = matching.connect_probability(m, rec, 1, 2,
                                        horizon_days=m.encounter_horizon_days)
    assert by_id[2]["p_connect"] >= conn["p_remote"] - 1e-6
    assert by_id[2]["p_connect"] >= (
        conn["p_meet"] * conn["p_follow_given_meet"] - 1e-6)
    assert by_id[2]["p_meet"] == pytest.approx(conn["p_meet"])
    assert by_id[2]["p_connect"] == pytest.approx(conn["p_connect_directed"],
                                                  abs=1e-6)


def test_connections_sort_connect(rich):
    m, rec = rich
    # 999 has no history anywhere: off-candidate, p_connect None, sorts last
    ranked = mli.ranked_connections(m, 1, RICH_IDS + [999], recsys=rec,
                                    sort="connect")
    keys = [(row["p_connect"] is None, -(row["p_connect"] or 0.0),
             row["user_id"]) for row in ranked]
    assert keys == sorted(keys)
    has_estimate = [row["p_connect"] is not None for row in ranked]
    assert has_estimate == sorted(has_estimate, reverse=True)
    assert ranked[-1]["user_id"] == 999
    assert ranked[-1]["p_meet"] is None and ranked[-1]["p_connect"] is None


def test_connections_null_encounter_model_honest(thin_m):
    ranked = mli.ranked_connections(thin_m, 1, list(range(1, 21)),
                                    now_ts=THIN_NOW_TS, sort="connect")
    assert ranked
    assert all(row["p_meet"] is None and row["p_connect"] is None
               for row in ranked)
    # sort=connect falls back to the mutual ordering
    keys = [(-row["p_mutual"], row["user_id"]) for row in ranked]
    assert keys == sorted(keys)


# ------------------------------------------------------------ pair story


def test_pair_story_connect_block_verbatim(rich):
    m, rec = rich
    story = mli.pair_story(m, 1, 2, recsys=rec)
    assert story["encounter_model_active"] is True
    assert story["encounter_caveat"] == mli.ENCOUNTER_CAVEAT
    assert "candidate-set conditioning" in story["encounter_caveat"]

    for block in (story["a_to_b"]["connect"], story["b_to_a"]["connect"]):
        assert block is not None
        assert set(block) == CONNECT_KEYS       # verbatim keys, none renamed
        for key in CONNECT_KEYS - {"already_connected"}:
            assert 0.0 <= block[key] <= 1.0, key
        assert isinstance(block["already_connected"], bool)
        assert block["p_connect_directed"] >= block["p_remote"] - 1e-12
        assert block["p_connect_directed"] >= (
            block["p_meet"] * block["p_follow_given_meet"] - 1e-12)

    direct = matching.connect_probability(m, rec, 1, 2,
                                          horizon_days=m.encounter_horizon_days)
    assert story["a_to_b"]["connect"]["p_meet"] == pytest.approx(direct["p_meet"])
    # existing directed-story fields are untouched by the addition
    assert 0.0 <= story["a_to_b"]["p"] <= 1.0
    assert story["a_to_b"]["prior"]["components"]


def test_pair_story_null_encounter_model_honest(thin_m):
    story = mli.pair_story(thin_m, 1, 2, now_ts=THIN_NOW_TS)
    assert story["encounter_model_active"] is False
    assert story["a_to_b"]["connect"] is None
    assert story["b_to_a"]["connect"] is None
    # the caveat is a property of the model class, served regardless
    assert story["encounter_caveat"] == mli.ENCOUNTER_CAVEAT


# ------------------------------------------------------------ predicted regulars


def test_predicted_regulars_ranked_and_bounded(rich):
    _m, rec = rich
    t0, t1 = NOW, NOW + timedelta(days=7)
    out = mli.venue_predicted_regulars(rec, VENUES[0], t0, t1)
    assert out["active"] is True and out["reason"] is None
    assert out["items"]
    ps = [item["p_visit"] for item in out["items"]]
    assert ps == sorted(ps, reverse=True)
    for item in out["items"]:
        assert 0.0 <= item["p_visit"] <= 1.0
        assert item["source"] == "visit_propensity"
        # history-based by design: every listed user has a real posterior
        assert (item["user_id"], VENUES[0]) in rec.propensity["per_pair"]


def test_predicted_regulars_exclude_bounce_people(rich):
    _m, rec = rich
    t0, t1 = NOW, NOW + timedelta(days=7)
    base = mli.venue_predicted_regulars(rec, VENUES[0], t0, t1)
    bounce_people = [item["user_id"] for item in base["items"][:2]]
    out = mli.venue_predicted_regulars(rec, VENUES[0], t0, t1,
                                       exclude_user_ids=bounce_people)
    listed = {item["user_id"] for item in out["items"]}
    assert not listed & set(bounce_people)
    # exclusion removes exactly those users, never anyone else
    assert listed == {item["user_id"] for item in base["items"]} - set(bounce_people)


def test_predicted_regulars_null_model_honest():
    bare = recs.RecommendationModel()
    assert bare.propensity is None
    out = mli.venue_predicted_regulars(bare, "p00", NOW, NOW + timedelta(days=7))
    assert out["active"] is False
    assert out["items"] == []
    assert isinstance(out["reason"], str) and out["reason"]


def test_predicted_regulars_unknown_venue_labeled_empty(rich):
    _m, rec = rich
    out = mli.venue_predicted_regulars(rec, "no_such_place", NOW,
                                       NOW + timedelta(days=7))
    assert out["active"] is True
    assert out["items"] == []
    assert isinstance(out["reason"], str) and out["reason"]


# ------------------------------------------------------------ status blocks


def test_encounter_status_verbatim(rich):
    m, _rec = rich
    st = mli.encounter_status(m)
    assert st["active"] is True
    assert st["auc_train"] == pytest.approx(m.encounter["auc_train"])
    assert st["n_pos"] == m.encounter["n_pos"]
    assert st["n"] == m.encounter["n"]
    assert st["horizon_days"] == m.encounter_horizon_days
    assert st["rho"] == pytest.approx(m.rho)
    assert st["rho_remote"] == pytest.approx(m.rho_remote)
    assert 0.5 <= st["auc_train"] <= 1.0


def test_encounter_status_null_model(thin_m):
    st = mli.encounter_status(thin_m)
    assert st["active"] is False
    assert st["auc_train"] is None and st["n_pos"] is None and st["n"] is None
    # base rates and horizon are measured/configured every fit regardless
    assert st["horizon_days"] == matching.ENCOUNTER_HORIZON_DAYS
    assert 0.0 < st["rho"] <= 0.5
    assert st["rho_remote"] >= 0.0


def test_propensity_status_verbatim(rich):
    _m, rec = rich
    st = mli.propensity_status(rec)
    assert st["active"] is True
    assert st["n_pairs"] == rec.propensity["diag"]["n_pairs"]
    assert st["n_venues_own_prior"] == rec.propensity["diag"]["n_venues_own_prior"]
    assert st["global_prior"]["alpha"] == pytest.approx(
        rec.propensity["global_prior"][0])
    assert st["global_prior"]["beta"] == pytest.approx(
        rec.propensity["global_prior"][1])
    assert st["window_weeks"] == rec.propensity["window_weeks"]


def test_propensity_status_null_model():
    st = mli.propensity_status(recs.RecommendationModel())
    assert st == {"active": False, "n_pairs": None,
                  "n_venues_own_prior": None, "global_prior": None,
                  "window_weeks": None}
