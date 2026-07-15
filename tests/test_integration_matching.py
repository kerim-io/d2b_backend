"""End-to-end tests for the EM-calibrated matching pipeline.

Builds a synthetic `raw` dict shaped exactly like _load_raw's return —
20 users, two shared evenings at one venue (co-presence, exposure and
post-connection evidence), at-venue and elsewhere follows with a fast
reciprocation and a close friendship, one bounce with invites and
attendees, mostly-empty agent profiles — and checks that _fit runs the
EM calibration when the flag is on, that pair_posterior stays
well-formed, and that a failing or disabled calibration falls back
cleanly to the hand-tuned constants.
"""

import math
from datetime import datetime, timedelta, timezone

import services.matching as matching

NOW = datetime(2026, 7, 1, 23, 0, tzinfo=timezone.utc)
N_USERS = 20
POSTERIOR_KEYS = {"mu", "sd", "p", "prior_mu", "taste", "graph",
                  "kappa", "magnetism", "idea", "contribs"}


def _day(days_ago: int, hour: int = 20, minute: int = 0) -> datetime:
    return (NOW - timedelta(days=days_ago)).replace(hour=hour, minute=minute)


def _make_raw() -> dict:
    checkins = []
    # users 1..10: two shared evenings at v1 -> two co-presence events per pair
    for days_ago in (10, 5):
        for uid in range(1, 11):
            checkins.append((uid, "v1", _day(days_ago, 20), _day(days_ago, 22)))
    # users 11..16: one shared evening at v2
    for uid in range(11, 17):
        checkins.append((uid, "v2", _day(7, 20), _day(7, 22)))

    follows = [
        # during the first v1 evening (at-venue); (1, 2) reciprocated fast
        # and close-friended
        (1, 2, _day(10, 20, 30), "accepted"),
        (2, 1, _day(10, 21, 0), None),
        (3, 4, _day(10, 20, 45), None),
        (5, 6, _day(10, 21, 15), None),
        # away from any shared check-in (elsewhere)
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


def _boom(*args, **kwargs):
    raise RuntimeError("synthetic calibration failure")


def test_fit_runs_calibration(monkeypatch):
    monkeypatch.setattr(matching, "USE_EM_CALIBRATION", True)
    m = matching._fit(_make_raw(), recsys=None)
    assert isinstance(m, matching.MatchingModel)
    # enough feature-bearing evidenced pairs to clear min_total_pairs
    assert len(m.evidence) >= 30
    table = getattr(m, "evidence_table", None)
    assert table is not None
    assert set(table) == set(matching.EVIDENCE)
    for y, sigma in table.values():
        assert math.isfinite(y) and math.isfinite(sigma) and sigma > 0
    assert len(m.cal_weights) == 4
    assert all(math.isfinite(w) for w in m.cal_weights)
    assert math.isfinite(m.cal_b)


def test_pair_posterior_well_formed(monkeypatch):
    monkeypatch.setattr(matching, "USE_EM_CALIBRATION", True)
    m = matching._fit(_make_raw(), recsys=None)
    assert (1, 2) in m.evidence
    post = matching.pair_posterior(m, 1, 2)
    assert set(post) == POSTERIOR_KEYS
    assert 0.0 <= post["p"] <= 1.0
    assert post["sd"] > 0.0
    assert math.isfinite(post["mu"]) and math.isfinite(post["prior_mu"])
    assert isinstance(post["idea"], bool)
    assert isinstance(post["contribs"], dict) and post["contribs"]
    for etype, contrib in post["contribs"].items():
        assert etype in matching.EVIDENCE
        assert math.isfinite(contrib)


def test_calibration_failure_falls_back(monkeypatch):
    monkeypatch.setattr(matching, "USE_EM_CALIBRATION", True)
    monkeypatch.setattr(matching, "calibrate_matching", _boom)
    m = matching._fit(_make_raw(), recsys=None)
    assert isinstance(m, matching.MatchingModel)
    assert getattr(m, "evidence_table", None) is None
    assert getattr(m, "cal_weights", None) is None
    assert getattr(m, "cal_b", None) is None

    res = matching.match_pair(m, 1, 2)
    assert 0.0 <= res["p_i_to_j"] <= 1.0
    assert 0.0 <= res["p_j_to_i"] <= 1.0
    assert 0.0 <= res["match_probability"] <= 1.0
    assert isinstance(res["reasons"], list) and res["reasons"]
    assert all(isinstance(r, str) for r in res["reasons"])
    assert set(res["_detail"]["i_to_j"]) == POSTERIOR_KEYS


def test_flag_off_never_calls_calibration(monkeypatch):
    monkeypatch.setattr(matching, "USE_EM_CALIBRATION", False)
    monkeypatch.setattr(matching, "calibrate_matching", _boom)
    m = matching._fit(_make_raw(), recsys=None)
    assert getattr(m, "evidence_table", None) is None
    post = matching.pair_posterior(m, 1, 2)
    assert set(post) == POSTERIOR_KEYS
    assert 0.0 <= post["p"] <= 1.0
