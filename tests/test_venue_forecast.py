"""Pure-math tests for services.venue_forecast — no database involved."""

import math
from datetime import datetime, timedelta, timezone

import pytest

from services.venue_forecast import (
    ARRIVAL_PROFILE,
    BETA_PRIOR_A,
    BETA_PRIOR_B,
    GEOFENCE_RADIUS_M,
    INTERVAL_Z,
    LATE_DECAY_MINUTES,
    P_DECLINED,
    PENDING_SHRINK,
    arrival_probability,
    follow_through_posterior,
    forecast_venue,
    haversine_m,
    within_geofence,
)

NOW = datetime(2026, 7, 14, 20, 0, tzinfo=timezone.utc)
VENUE = {"place_id": "pl_1", "name": "The Hart", "lat": 51.52, "lng": -0.15}


def _bounce(bounce_id=1, minutes_from_now=60, title="hunt"):
    return {"bounce_id": bounce_id, "title": title,
            "bounce_time": NOW + timedelta(minutes=minutes_from_now)}


def _inv(user_id, bounce_id=1, role="accepted", shown=0, committed=0, arrived_at=None):
    return {"user_id": user_id, "bounce_id": bounce_id, "role": role,
            "n_shown_up": shown, "n_committed": committed, "arrived_at": arrived_at}


# ---------------------------------------------------------------- Beta posterior


def test_posterior_cold_start_is_prior_mean():
    assert follow_through_posterior(0, 0) == pytest.approx(
        BETA_PRIOR_A / (BETA_PRIOR_A + BETA_PRIOR_B))
    assert follow_through_posterior(0, 0) == pytest.approx(0.6)


def test_posterior_moves_with_strong_history():
    reliable = follow_through_posterior(18, 20)
    flaky = follow_through_posterior(0, 10)
    assert reliable == pytest.approx((BETA_PRIOR_A + 18) / (BETA_PRIOR_A + BETA_PRIOR_B + 20))
    assert reliable > 0.8
    assert flaky == pytest.approx(BETA_PRIOR_A / (BETA_PRIOR_A + BETA_PRIOR_B + 10))
    assert flaky < 0.25


def test_posterior_guards_degenerate_counts():
    # shown > committed and negatives must not produce p > 1 or crash
    assert 0.0 < follow_through_posterior(10, 3) < 1.0
    assert 0.0 < follow_through_posterior(-4, -9) < 1.0


# ---------------------------------------------------------------- per-invitee p


def test_arrival_probability_by_role():
    assert arrival_probability("declined") == pytest.approx(P_DECLINED)
    assert arrival_probability("accepted") == pytest.approx(0.6)
    assert arrival_probability("creator") == pytest.approx(0.6)
    assert arrival_probability("pending") == pytest.approx(0.6 * PENDING_SHRINK)
    assert arrival_probability("maybe") == pytest.approx(0.6 * PENDING_SHRINK)
    assert arrival_probability("pending", arrived=True) == 1.0


def test_lateness_decay():
    base = arrival_probability("accepted")
    assert arrival_probability("accepted", minutes_late=-30) == pytest.approx(base)
    assert arrival_probability("accepted", minutes_late=0) == pytest.approx(base)
    one_tau = arrival_probability("accepted", minutes_late=LATE_DECAY_MINUTES)
    assert one_tau == pytest.approx(base * math.exp(-1))
    assert arrival_probability("accepted", minutes_late=300) < 0.01


def test_arrived_users_ignore_decay():
    assert arrival_probability("accepted", minutes_late=500, arrived=True) == 1.0


# ---------------------------------------------------------------- aggregation


def test_poisson_binomial_aggregate():
    bounces = [_bounce()]
    invitees = [
        _inv(1, role="creator"),                      # 0.6
        _inv(2, role="accepted", shown=8, committed=8),  # 11/13
        _inv(3, role="declined"),                     # 0.05
        _inv(4, role="pending"),                      # 0.3
    ]
    ps = [0.6, 11 / 13, 0.05, 0.3]
    out = forecast_venue(VENUE, bounces, invitees, NOW)
    expected = sum(ps)
    var = sum(p * (1 - p) for p in ps)
    assert out["expected"] == pytest.approx(expected, abs=0.01)
    assert out["low"] == pytest.approx(max(0.0, expected - INTERVAL_Z * math.sqrt(var)), abs=0.01)
    assert out["high"] == pytest.approx(expected + INTERVAL_Z * math.sqrt(var), abs=0.01)
    assert out["arrived_count"] == 0
    assert out["invited_count"] == 4
    assert out["bounces"][0]["invited"] == 4


def test_interval_floored_at_arrived_count():
    bounces = [_bounce(minutes_from_now=-10)]
    arrived = [_inv(i, arrived_at=NOW - timedelta(minutes=5)) for i in range(3)]
    # Ten chronic flakes, pending: p = (3/25) * 0.5 * decay — tiny but nonzero
    flakes = [_inv(100 + i, role="pending", shown=0, committed=20) for i in range(10)]
    out = forecast_venue(VENUE, bounces, arrived + flakes, NOW)
    assert out["arrived_count"] == 3
    assert out["expected"] >= 3.0
    assert out["low"] == pytest.approx(3.0)  # raw lower bound would dip below 3
    assert out["high"] >= out["low"]


def test_user_deduped_across_overlapping_bounces():
    bounces = [_bounce(1, 30), _bounce(2, 90)]
    invitees = [
        _inv(7, bounce_id=1, role="accepted"),   # 0.6
        _inv(7, bounce_id=2, role="pending"),    # 0.3 — same person, must not double-count
    ]
    out = forecast_venue(VENUE, bounces, invitees, NOW)
    assert out["invited_count"] == 1
    assert out["expected"] == pytest.approx(0.6, abs=0.01)  # max p, not the 0.9 sum


# ---------------------------------------------------------------- timeline


def test_timeline_mass_conservation_and_monotonicity():
    bounces = [_bounce(1, 30), _bounce(2, 240)]
    invitees = [
        _inv(1, bounce_id=1, role="creator"),
        _inv(2, bounce_id=1, role="accepted", shown=5, committed=6),
        _inv(3, bounce_id=1, arrived_at=NOW - timedelta(minutes=2)),
        _inv(4, bounce_id=2, role="pending"),
        _inv(5, bounce_id=2, role="declined"),
    ]
    out = forecast_venue(VENUE, bounces, invitees, NOW)
    timeline = out["timeline"]
    assert timeline, "timeline must not be empty"
    cums = [pt["expected_cumulative"] for pt in timeline]
    assert all(b >= a for a, b in zip(cums, cums[1:]))
    assert cums[-1] == pytest.approx(out["expected"], abs=0.02)
    # 30-min bucket spacing
    t0 = datetime.fromisoformat(timeline[0]["t_iso"])
    t1 = datetime.fromisoformat(timeline[1]["t_iso"])
    assert (t1 - t0) == timedelta(minutes=30)


def test_arrival_profile_sums_to_one():
    assert sum(f for _, f in ARRIVAL_PROFILE) == pytest.approx(1.0)


def test_forecast_degenerate_no_invitees():
    out = forecast_venue(VENUE, [_bounce()], [], NOW)
    assert out["expected"] == 0.0
    assert out["low"] == 0.0 and out["high"] == 0.0
    assert out["invited_count"] == 0
    assert out["timeline"][-1]["expected_cumulative"] == pytest.approx(0.0)


# ---------------------------------------------------------------- geofence


def test_geofence_radius_decision():
    lat, lng = 51.52, -0.15
    deg_per_m = 1.0 / 111_320.0
    inside = lat + 100 * deg_per_m       # ~100 m north
    outside = lat + 200 * deg_per_m      # ~200 m north
    assert within_geofence(inside, lng, lat, lng)
    assert not within_geofence(outside, lng, lat, lng)
    assert haversine_m(inside, lng, lat, lng) == pytest.approx(100, rel=0.05)
    # custom radius override
    assert within_geofence(outside, lng, lat, lng, radius_m=250)
    assert GEOFENCE_RADIUS_M == 150.0
