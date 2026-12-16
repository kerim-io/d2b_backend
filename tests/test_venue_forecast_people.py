"""Pure-math tests for the per-user breakdown and explicit-window additions
to services.venue_forecast — no database involved. The default output of
forecast_venue must stay byte-identical to the pre-refactor shape."""

from datetime import datetime, timedelta, timezone

import pytest

from services.venue_forecast import (
    P_DECLINED,
    _resolve_window,
    arrival_probability,
    follow_through_posterior,
    forecast_venue,
)

NOW = datetime(2026, 7, 14, 20, 0, tzinfo=timezone.utc)
VENUE = {"place_id": "pl_1", "name": "The Hart", "lat": 51.52, "lng": -0.15}

PUBLIC_KEYS = {"place_id", "name", "lat", "lng", "expected", "low", "high",
               "arrived_count", "invited_count", "bounces", "timeline"}


def _bounce(bounce_id=1, minutes_from_now=60, title="hunt"):
    return {"bounce_id": bounce_id, "title": title,
            "bounce_time": NOW + timedelta(minutes=minutes_from_now)}


def _inv(user_id, bounce_id=1, role="accepted", shown=0, committed=0, arrived_at=None):
    return {"user_id": user_id, "bounce_id": bounce_id, "role": role,
            "n_shown_up": shown, "n_committed": committed, "arrived_at": arrived_at}


def _mixed_invitees():
    return [
        _inv(7, bounce_id=1, role="pending"),                      # 0.3
        _inv(7, bounce_id=2, role="accepted", shown=4, committed=5),  # 0.7 wins
        _inv(8, bounce_id=1, arrived_at=NOW - timedelta(minutes=3)),  # 1.0
        _inv(9, bounce_id=1, role="declined"),                     # 0.05
    ]


def test_no_people_key_by_default():
    bounces = [_bounce(1, 30), _bounce(2, 90)]
    out = forecast_venue(VENUE, bounces, _mixed_invitees(), NOW)
    assert set(out) == PUBLIC_KEYS  # exact pre-refactor key set, no "people"


def test_people_dedupe_and_status():
    bounces = [_bounce(1, 30), _bounce(2, 90)]
    out = forecast_venue(VENUE, bounces, _mixed_invitees(), NOW,
                         include_people=True)
    people = {p["user_id"]: p for p in out["people"]}
    assert len(out["people"]) == 3          # user 7 deduped at max p

    p7 = people[7]
    assert p7["p"] == pytest.approx(arrival_probability("accepted", 4, 5))
    assert p7["status"] == "accepted" and p7["role"] == "accepted"
    assert p7["bounce_ids"] == [1, 2]       # both bounces, not just the winner
    assert p7["n_shown_up"] == 4 and p7["n_committed"] == 5
    assert p7["follow_through_posterior"] == pytest.approx(
        follow_through_posterior(4, 5))
    assert p7["minutes_late"] == 0.0        # winning bounce is in the future
    assert p7["arrived_at"] is None

    p8 = people[8]
    assert p8["p"] == 1.0
    assert p8["status"] == "arrived"
    assert p8["minutes_late"] is None
    assert p8["arrived_at"] == (NOW - timedelta(minutes=3)).isoformat()

    p9 = people[9]
    assert p9["status"] == "declined"
    assert p9["p"] == pytest.approx(P_DECLINED)


def test_people_sorted_and_probabilities_valid():
    bounces = [_bounce(1, 30), _bounce(2, 90)]
    out = forecast_venue(VENUE, bounces, _mixed_invitees(), NOW,
                         include_people=True)
    ps = [p["p"] for p in out["people"]]
    assert ps == sorted(ps, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in ps)
    # the people rows ARE the aggregate: expected == sum of deduped p
    assert out["expected"] == pytest.approx(sum(ps), abs=0.01)
    assert out["invited_count"] == len(out["people"])


def test_resolve_window():
    start, end = _resolve_window(NOW)
    assert start == NOW - timedelta(hours=3)
    assert end == NOW + timedelta(hours=24)

    explicit_start = datetime(2026, 7, 10, 18, 0, tzinfo=timezone.utc)
    explicit_end = datetime(2026, 7, 11, 4, 0, tzinfo=timezone.utc)
    assert _resolve_window(NOW, explicit_start, explicit_end) == (
        explicit_start, explicit_end)

    naive = datetime(2026, 7, 10, 18, 0)
    start, end = _resolve_window(NOW, naive, naive + timedelta(hours=4))
    assert start.tzinfo is not None and end.tzinfo is not None
    assert start == naive.replace(tzinfo=timezone.utc)
    assert end == naive.replace(tzinfo=timezone.utc) + timedelta(hours=4)
