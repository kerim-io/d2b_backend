"""Integration tests for the encounter + visit-propensity engine wiring.

Covers the two flag-guarded extensions:

  services.matching  (USE_ENCOUNTER_MODEL)  — _fit trains the time-split
    encounter model from the raw check-in intervals and serves it through
    encounter_probability_for_pair / connect_probability.
  services.recommendations (USE_VISIT_PROPENSITY) — _fit fits the
    Gamma-Poisson visit-propensity model from the same check-in rows and
    serves it through visit_probability_for (MF-percentile tilt on cold
    pairs).

Two synthetic worlds: the small raw dicts reused from
test_integration_matching / test_integration_recsys (thin data, fallback
and flag-off paths), plus a rich seeded clique world — 4 cliques of 10
users favoring two venues each over 100 nights — dense enough for the
encounter fit to clear its 30-positive threshold. All seeded and
deterministic; the rich fits are module-scoped so the file stays fast.
"""

import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

import services.matching as matching
import services.recommendations as recs
from services.em.encounter import P_MAX, P_MIN

from test_integration_matching import _make_raw as make_small_matching_raw
from test_integration_recsys import _make_raw as make_small_recsys_raw

NOW = datetime(2026, 7, 1, 22, 0, tzinfo=timezone.utc)
BASE_LAT, BASE_LNG = 47.5596, 7.5886          # Basel
N_CLIQUES, N_PER = 4, 10
N_USERS = N_CLIQUES * N_PER
N_DAYS = 100
VENUES = [f"e{k}" for k in range(8)]

CONNECT_PROB_KEYS = {"p_meet", "p_follow_given_meet", "p_remote",
                     "p_connect_directed", "p_connect_mutual_lower_bound"}
CONNECT_KEYS = CONNECT_PROB_KEYS | {"already_connected"}


def _boom(*args, **kwargs):
    raise RuntimeError("synthetic fit failure")


def _clique(uid: int) -> int:
    return (uid - 1) // N_PER


# ------------------------------------------------------------ rich world


def _make_history(seed=7):
    """(uid, pid, checkin_dt, checkout_dt) rows: each clique favors its two
    venues (80%) on shared nights, otherwise roams the common pool — so
    same-clique pairs keep co-occurring and cross-clique pairs mostly only
    share decayed venue mass."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(N_DAYS):
        night = (NOW - timedelta(days=N_DAYS - d)).replace(hour=21, minute=0)
        for uid in range(1, N_USERS + 1):
            if rng.random() >= 0.5:
                continue
            if rng.random() < 0.8:
                pid = VENUES[2 * _clique(uid) + int(rng.integers(0, 2))]
            else:
                pid = VENUES[int(rng.integers(0, len(VENUES)))]
            start = night + timedelta(minutes=int(rng.integers(-40, 41)))
            rows.append((uid, pid, start, start + timedelta(minutes=150)))
    return rows


def _follows():
    """Intra-clique follows at quiet noon hours (never co-present ->
    classified remote), all well before the 30-day encounter split."""
    out = []
    for q in range(N_CLIQUES):
        base = q * N_PER + 1
        noon = (NOW - timedelta(days=60)).replace(hour=12, minute=0)
        out.append((base, base + 1, noon, "accepted"))
        out.append((base + 1, base, noon + timedelta(days=1), None))
        out.append((base + 2, base + 3, noon + timedelta(days=2), None))
    return out


def _make_rich_matching_raw(history) -> dict:
    return {
        "checkins": history,
        "follows": _follows(),
        "invites": [],
        "attendees": [],
        "profiles": [(uid, None, None) for uid in range(1, N_USERS + 1)],
        "now": NOW,
    }


def _make_rich_recsys_raw(history) -> dict:
    rng = np.random.default_rng(3)
    coords = {pid: (BASE_LAT + 0.01 * float(rng.normal()),
                    BASE_LNG + 0.01 * float(rng.normal()))
              for pid in VENUES}
    places = [(k + 1, pid, f"Venue {pid}", f"{k} Teststrasse",
               coords[pid][0], coords[pid][1], '["bar"]', k)
              for k, pid in enumerate(VENUES)]
    checkins = [(uid, pid, cin, coords[pid][0], coords[pid][1])
                for uid, pid, cin, _cout in history]
    follows = [(f, g, cf) for f, g, _t, cf in _follows()]
    return {
        "checkins": checkins, "old_checkins": [], "bounces": [],
        "feed_posts": [], "events": [], "follows": follows,
        "places": places, "now": NOW,
    }


@pytest.fixture(scope="module")
def rich():
    """(matching_model, recsys_model) fit on the rich world, flags at their
    shipped defaults (both True)."""
    assert matching.USE_ENCOUNTER_MODEL and recs.USE_VISIT_PROPENSITY
    history = _make_history()
    rec = recs._fit(_make_rich_recsys_raw(history))
    m = matching._fit(_make_rich_matching_raw(history), recsys=rec)
    return m, rec


# ------------------------------------------------------------ encounter ON


def test_encounter_model_fits_with_flag_on(rich):
    m, _rec = rich
    assert m.encounter is not None
    for key in ("w", "b", "feat_mean", "feat_std", "auc_train", "n_pos", "n"):
        assert key in m.encounter
    assert m.encounter["n_pos"] >= 30
    assert m.encounter["n"] > m.encounter["n_pos"]
    assert 0.5 <= m.encounter["auc_train"] <= 1.0
    assert m.encounter_horizon_days == matching.ENCOUNTER_HORIZON_DAYS
    # base rates measured and stored
    assert 0.0 < m.rho <= 0.5
    assert m.rho_remote > 0.0       # the noon follows are all remote


def test_encounter_probability_for_pair(rich):
    m, rec = rich
    p = matching.encounter_probability_for_pair(m, rec, 1, 2)
    assert p is not None
    assert P_MIN <= p <= P_MAX
    # planted structure: same-clique pairs outrank cross-clique pairs
    same = [matching.encounter_probability_for_pair(m, rec, i, j)
            for i in range(1, 6) for j in range(i + 1, 7)]
    cross = [matching.encounter_probability_for_pair(m, rec, i, j)
             for i in range(1, 6) for j in range(21, 27)]
    assert all(x is not None for x in same + cross)
    assert np.mean(same) > np.mean(cross)


def test_encounter_off_candidate_pairs_get_no_estimate(rich):
    m, rec = rich
    # user 999 has no check-ins, ties or history anywhere: off-candidate
    assert matching.encounter_probability_for_pair(m, rec, 1, 999) is None
    assert matching.connect_probability(m, rec, 1, 999) is None
    # self-pairs are never scored
    assert matching.encounter_probability_for_pair(m, rec, 1, 1) is None


def test_connect_probability_well_formed(rich):
    m, rec = rich
    res = matching.connect_probability(m, rec, 1, 2)
    assert res is not None
    assert set(res) == CONNECT_KEYS
    for key in CONNECT_PROB_KEYS:
        v = res[key]
        assert 0.0 <= v <= 1.0, key
        assert math.isfinite(v)
    assert isinstance(res["already_connected"], bool)
    assert res["p_remote"] <= 0.5
    # composing channels can only add probability over either channel alone
    assert res["p_connect_directed"] >= res["p_remote"] - 1e-12
    assert res["p_connect_directed"] >= (
        res["p_meet"] * res["p_follow_given_meet"] - 1e-12
    )
    assert res["p_connect_mutual_lower_bound"] <= res["p_connect_directed"] + 1e-12


def test_connect_probability_horizon_rescaling(rich):
    m, rec = rich
    p_fit = matching.encounter_probability_for_pair(m, rec, 1, 2)
    res7 = matching.connect_probability(m, rec, 1, 2, horizon_days=7)
    res30 = matching.connect_probability(m, rec, 1, 2, horizon_days=30)
    res60 = matching.connect_probability(m, rec, 1, 2, horizon_days=60)
    assert res30["p_meet"] == pytest.approx(p_fit)   # fitted horizon: identity
    assert res60["p_meet"] >= res30["p_meet"]        # longer horizon, more meeting
    # The remote channel is measured over HISTORY_WINDOW_DAYS and must be
    # rescaled to the horizon too — not served at its 180-day level.
    assert 0.0 < res7["p_remote"] < res30["p_remote"] < res60["p_remote"]
    p_window = min(m.rho_remote * (res30["p_follow_given_meet"] / m.rho), 1.0)
    expected30 = min(1.0 - (1.0 - p_window) ** (30.0 / matching.HISTORY_WINDOW_DAYS), 0.5)
    assert res30["p_remote"] == pytest.approx(expected30)


def test_connect_probability_flags_already_connected(rich):
    """Realized follows must be distinguishable from prospective ones: the
    directed probabilities for an existing follow describe an accomplished
    connection, and callers ranking question (1) need to know that."""
    m, rec = rich
    assert 2 in m.following.get(1, set())            # planted intra-clique follow
    res = matching.connect_probability(m, rec, 1, 2)
    assert res["already_connected"] is True
    # same clique, no follow either way between 5 and 7
    assert 7 not in m.following.get(5, set())
    res_new = matching.connect_probability(m, rec, 5, 7)
    assert res_new is not None
    assert res_new["already_connected"] is False


def test_serving_mass_is_checkin_only_and_tie_capped(rich):
    """The off-candidate gate and feature scale must match training: a pair
    whose only overlap is weak view-signal mass in the recsys interaction
    matrix (no check-ins, no tie, no co-presence) gets NO estimate, and the
    served tie never exceeds TIE_MUTUAL (training carries no close-friend
    upgrade — acceptance is not reconstructible as-of-split)."""
    m, rec = rich
    # 998/999 exist only in a recsys-like state with feed-view mass at a
    # shared venue — the model was never trained on such pairs.
    fake_rec = SimpleNamespace(
        user_index={998: 0, 999: 1},
        R_sparse={0: {5: 0.23}, 1: {5: 0.23}},
        ties={},
        centroids={},
    )
    assert m.encounter is not None
    assert 998 not in m.checkin_mass and 999 not in m.checkin_mass
    assert matching.encounter_probability_for_pair(m, fake_rec, 998, 999) is None
    assert matching.connect_probability(m, fake_rec, 998, 999) is None
    # (1, 2) are close friends in the recsys ties (strength 1.5): the
    # encounter-serving tie is capped at the training maximum.
    assert max(rec.ties.get(1, {}).get(2, 0.0),
               rec.ties.get(2, {}).get(1, 0.0)) == matching.TIE_CLOSE_FRIEND
    _mass, _d, tie = matching._live_pair_context(m, rec, 1, 2)
    assert tie == matching.TIE_MUTUAL
    assert _mass > 0.0                               # real shared check-in mass


def test_presplit_graph_embeddings_exclude_label_window_edges():
    """Time-split honesty for the graph_sim training feature: follows (or
    co-attendance) inside the label window must contribute NOTHING — the
    leak that inflated graph_sim to 1.0 for exactly the label-positive
    pairs."""
    split = 1_000_000.0
    # only label-window activity: nothing is knowable at the split
    post_follows = {(1, 2): split + 10.0, (2, 1): split + 20.0}
    idx, G = matching._presplit_graph_embeddings({}, post_follows, split)
    assert idx == {} and G is None
    # pre-split mutual follow embeds; the post-split pair stays invisible
    follows = {(1, 2): split - 10.0, (2, 1): split - 5.0,
               (3, 4): split + 1.0, (4, 3): split + 2.0}
    idx, G = matching._presplit_graph_embeddings({}, follows, split)
    assert set(idx) == {1, 2}
    gi, gj = G[idx[1]], G[idx[2]]
    sim = float(gi @ gj) / (float(gi @ gi) ** 0.5 * float(gj @ gj) ** 0.5)
    assert sim > 0.5


# ------------------------------------------------------------ encounter fallbacks


def test_thin_data_yields_no_encounter_model():
    """The small matching world has < 30 positive candidate pairs: the fit
    must return honestly with encounter=None, never fabricate a model."""
    m = matching._fit(make_small_matching_raw(), recsys=None)
    assert m.encounter is None
    assert matching.connect_probability(m, None, 1, 2) is None
    # legacy posterior path unaffected
    res = matching.match_pair(m, 1, 2)
    assert 0.0 <= res["match_probability"] <= 1.0


def test_matching_flag_off_legacy_intact(monkeypatch):
    monkeypatch.setattr(matching, "USE_ENCOUNTER_MODEL", False)
    monkeypatch.setattr(matching, "fit_encounter", _boom)
    monkeypatch.setattr(matching, "build_encounter_training_set", _boom)
    m = matching._fit(make_small_matching_raw(), recsys=None)
    assert m.encounter is None
    assert matching.encounter_probability_for_pair(m, None, 1, 2) is None
    assert matching.connect_probability(m, None, 1, 2) is None
    # base rates are still measured (cheap, flag-independent)
    assert 0.0 < m.rho <= 0.5 and m.rho_remote >= 0.0
    res = matching.match_pair(m, 1, 2)
    assert 0.0 <= res["p_i_to_j"] <= 1.0
    assert 0.0 <= res["p_j_to_i"] <= 1.0
    assert 0.0 <= res["match_probability"] <= 1.0
    assert isinstance(res["reasons"], list) and res["reasons"]


def test_encounter_failure_falls_back(monkeypatch):
    monkeypatch.setattr(matching, "build_encounter_training_set", _boom)
    m = matching._fit(make_small_matching_raw(), recsys=None)
    assert m.encounter is None
    res = matching.match_pair(m, 1, 2)
    assert 0.0 <= res["match_probability"] <= 1.0


# ------------------------------------------------------------ propensity ON


def test_propensity_fits_with_flag_on(rich):
    m_match, rec = rich
    assert rec.propensity is not None
    assert rec.propensity["diag"]["n_pairs"] > 0
    assert rec.propensity["per_pair"]


def test_visit_probability_for_in_unit_interval():
    m = recs._fit(make_small_recsys_raw())
    assert m.propensity is not None
    t0 = m.propensity["now"]
    t1 = t0 + timedelta(days=7)

    # warm pair: straight from the (user, venue) posterior
    uid, pid = next(iter(m.propensity["per_pair"]))
    p_warm = recs.visit_probability_for(m, uid, pid, t0, t1)
    assert 0.0 <= p_warm <= 1.0

    # cold pair: known user x known venue with no history -> MF tilt path
    visited = {v for (u, v) in m.propensity["per_pair"] if u == 1}
    cold_pid = next(pid for pid in m.venue_index if pid not in visited)
    p_cold = recs.visit_probability_for(m, 1, cold_pid, t0, t1)
    assert 0.0 <= p_cold <= 1.0

    # unknown venue: global prior, still a probability
    p_unknown = recs.visit_probability_for(m, 1, "no_such_place", t0, t1)
    assert 0.0 <= p_unknown <= 1.0

    # empty window
    assert recs.visit_probability_for(m, uid, pid, t1, t0) == 0.0


def test_propensity_regular_beats_stranger(rich):
    """A clique member at their favorite venue must out-probability a user
    from another clique who never goes there, over the same week."""
    _m, rec = rich
    t0, t1 = NOW, NOW + timedelta(days=7)
    p_regular = recs.visit_probability_for(rec, 1, VENUES[0], t0, t1)
    p_stranger = recs.visit_probability_for(rec, 40, VENUES[0], t0, t1)
    assert 0.0 <= p_stranger <= 1.0
    assert p_regular > p_stranger


# ------------------------------------------------------------ propensity fallbacks


def test_recsys_flag_off_legacy_intact(monkeypatch):
    monkeypatch.setattr(recs, "USE_VISIT_PROPENSITY", False)
    monkeypatch.setattr(recs, "fit_propensity", _boom)
    m = recs._fit(make_small_recsys_raw())
    assert m.propensity is None
    assert recs.visit_probability_for(m, 1, "p00", NOW, NOW + timedelta(days=7)) is None
    suggestions = recs.recommend_for_user(m, 1, limit=5)
    assert suggestions
    for s in suggestions:
        assert 0.0 <= s["score"] <= 1.0
        assert isinstance(s["reasons"], list) and s["reasons"]


def test_propensity_failure_falls_back(monkeypatch):
    monkeypatch.setattr(recs, "fit_propensity", _boom)
    m = recs._fit(make_small_recsys_raw())
    assert m.propensity is None
    suggestions = recs.recommend_for_user(m, 1, limit=5)
    assert suggestions
