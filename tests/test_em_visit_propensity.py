"""Tests for services.em.visit_propensity (Gamma-Poisson visit propensity)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from services.em.visit_propensity import (
    FALLBACK_PRIOR,
    effective_weeks,
    expected_visitors,
    fit_propensity,
    visit_probability,
)

UTC = timezone.utc
NOW = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)           # Monday noon
LAST_FRIDAY = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)    # most recent Friday
WEEK = timedelta(weeks=1)

# Next Friday night, in the future of NOW: Fri 17:00 -> Sat 03:00.
FRI_T0 = LAST_FRIDAY + WEEK + timedelta(hours=17)
FRI_T1 = FRI_T0 + timedelta(hours=10)
# Next Tuesday morning: Tue 09:00 -> 12:00.
TUE_T0 = datetime(2026, 1, 6, 9, 0, tzinfo=UTC)
TUE_T1 = TUE_T0 + timedelta(hours=3)


def _fri(weeks_back: int, hour: int, minute: int = 0) -> datetime:
    """A Friday `weeks_back` weeks before the most recent Friday."""
    return (LAST_FRIDAY + timedelta(hours=hour, minutes=minute)
            - weeks_back * WEEK)


def _vreg_rows() -> list[tuple]:
    """One venue, five planted personas over the last ~8 weeks:

    reg     every Friday 21:00 for 8 weeks (the weekly regular)
    fan     three Friday-night check-ins per week for 8 weeks
    casual  Friday 22:00 every other week (4 visits)
    half    Friday 21:00 on the four oldest weeks only
    once    a single Wednesday-afternoon visit ~4 weeks ago
    """
    rows = []
    for k in range(8):
        rows.append(("reg", "vreg", _fri(k, 21)))
        rows.append(("fan", "vreg", _fri(k, 19)))
        rows.append(("fan", "vreg", _fri(k, 21, 30)))
        rows.append(("fan", "vreg", _fri(k, 23)))
    for k in (1, 3, 5, 7):
        rows.append(("casual", "vreg", _fri(k, 22)))
    for k in (4, 5, 6, 7):
        rows.append(("half", "vreg", _fri(k, 21)))
    rows.append(("once", "vreg", datetime(2025, 12, 10, 15, 0, tzinfo=UTC)))
    return rows


def _vshr_rows() -> list[tuple]:
    """Shrinkage venue: light/heavy share raw rate ~1/week on very different
    evidence; three infrequent fillers push the venue prior mean well below
    1 so the pull toward it is visible. Plus a thin 2-user venue."""
    rows = [("light", "vshr", NOW - timedelta(days=7))]
    rows += [("heavy", "vshr", _fri(k, 20)) for k in range(8)]
    rows.append(("f1", "vshr", NOW - 15 * WEEK))
    rows.append(("f2", "vshr", NOW - 12 * WEEK))
    rows += [("f3", "vshr", NOW - 14 * WEEK), ("f3", "vshr", NOW - 7 * WEEK)]
    rows += [("ua", "vthin", NOW - 3 * WEEK), ("ua", "vthin", NOW - 1 * WEEK),
             ("ub", "vthin", NOW - 2 * WEEK)]
    return rows


def test_weekly_regular_high_on_friday_night_near_zero_tuesday():
    model = fit_propensity(_vreg_rows(), NOW)
    p_fri = visit_probability(model, "reg", "vreg", FRI_T0, FRI_T1)
    assert 0.6 < p_fri < 0.9
    p_tue = visit_probability(model, "reg", "vreg", TUE_T0, TUE_T1)
    assert p_tue < 0.02
    # One-time visitor (midweek, weeks ago): low P for the Friday window.
    p_once = visit_probability(model, "once", "vreg", FRI_T0, FRI_T1)
    assert p_once < 0.3
    assert p_once < p_fri / 2


def test_model_structure_and_diagnostics():
    model = fit_propensity(_vreg_rows(), NOW)
    assert ("reg", "vreg") in model["per_pair"]
    a, b = model["per_pair"][("reg", "vreg")]
    assert a > 8.0 and b > 7.0            # prior + 8 counts / ~7.4 weeks
    assert model["diag"]["n_pairs"] == 5
    assert model["diag"]["n_venues_own_prior"] == 1
    assert not model["diag"]["global_prior_is_fallback"]
    for how in (model["user_how"]["reg"], model["venue_how"]["vreg"]):
        assert how.shape == (168,)
        assert abs(float(how.sum()) - 1.0) < 1e-9
        assert np.all(how > 0.0)          # Laplace smoothing
    for span in model["span_weeks"].values():
        assert 1.0 <= span <= model["window_weeks"]


def test_empirical_bayes_shrinkage_and_thin_venue_guard():
    model = fit_propensity(_vshr_rows(), NOW)
    a_v, b_v = model["venue_prior"]["vshr"]
    prior_mean = a_v / b_v
    al, bl = model["per_pair"][("light", "vshr")]     # 1 visit / 1 week
    ah, bh = model["per_pair"][("heavy", "vshr")]     # 8 visits / ~7.4 weeks
    mean_l, mean_h = al / bl, ah / bh
    # Both raw rates ~1/week; the thin history shrinks harder toward the
    # (lower) venue prior mean than the long one.
    assert prior_mean < 0.7
    assert abs(mean_l - prior_mean) < abs(mean_h - prior_mean)
    assert prior_mean < mean_l < mean_h
    # More evidence -> tighter posterior over the rate.
    assert ah / bh ** 2 < al / bl ** 2
    assert ah > al and bh > bl
    # Venue with 2 users: falls back to the (moment-matched) global prior.
    assert model["venue_prior"]["vthin"] == model["global_prior"]
    assert model["venue_prior"]["vshr"] != model["global_prior"]
    assert not model["diag"]["global_prior_is_fallback"]


def test_window_monotonicity_normalization_additivity():
    model = fit_propensity(_vreg_rows(), NOW)
    # P is non-decreasing as the window grows.
    ends = [FRI_T0 + timedelta(hours=h) for h in (2, 6, 10, 34)]
    ends += [FRI_T0 + WEEK, FRI_T0 + 2 * WEEK]
    ps = [visit_probability(model, "reg", "vreg", FRI_T0, t1) for t1 in ends]
    assert all(b >= a for a, b in zip(ps, ps[1:]))
    # Any profile over a full calendar week gives w_eff = (t1-t0)/1week.
    assert abs(effective_weeks(model, "reg", "vreg", FRI_T0, FRI_T0 + WEEK)
               - 1.0) < 1e-9
    assert abs(effective_weeks(model, "reg", "vreg", FRI_T0, FRI_T0 + 2 * WEEK)
               - 2.0) < 1e-9
    # Coverage is additive across a split, even off hour boundaries.
    a = FRI_T0 + timedelta(minutes=13)
    b = a + timedelta(minutes=47)
    c = b + timedelta(hours=3, minutes=11)
    w_ab = effective_weeks(model, "reg", "vreg", a, b)
    w_bc = effective_weeks(model, "reg", "vreg", b, c)
    w_ac = effective_weeks(model, "reg", "vreg", a, c)
    assert w_ab > 0.0 and w_bc > 0.0
    assert abs((w_ab + w_bc) - w_ac) < 1e-9


def test_closed_form_matches_monte_carlo():
    model = fit_propensity(_vreg_rows(), NOW)
    alpha, beta = model["per_pair"][("reg", "vreg")]
    w_eff = effective_weeks(model, "reg", "vreg", FRI_T0, FRI_T1)
    p = visit_probability(model, "reg", "vreg", FRI_T0, FRI_T1)
    rng = np.random.default_rng(42)
    lam = rng.gamma(alpha, 1.0 / beta, size=200_000)
    p_mc = float((rng.poisson(lam * w_eff) >= 1).mean())
    assert abs(p - p_mc) < 0.02


def test_empty_history_and_cold_start_fallbacks():
    empty = fit_propensity([], NOW)
    assert empty["global_prior"] == FALLBACK_PRIOR
    assert empty["per_pair"] == {}
    assert empty["diag"]["global_prior_is_fallback"]
    # Prior-only P over a 10h window: strictly positive, honestly small.
    p = visit_probability(empty, "nobody", "nowhere", FRI_T0, FRI_T1)
    assert 0.0 < p < 0.05
    assert expected_visitors(empty, "nowhere", FRI_T0, FRI_T1) == []
    # Inverted / empty windows.
    assert visit_probability(empty, "u", "v", FRI_T1, FRI_T0) == 0.0
    assert visit_probability(empty, "u", "v", FRI_T0, FRI_T0) == 0.0

    # Cold start at a known venue: affinity percentile tilts the prior.
    model = fit_propensity(_vreg_rows(), NOW)
    p_lo = visit_probability(model, "stranger", "vreg", FRI_T0, FRI_T1,
                             affinity_percentile=0.05)
    p_med = visit_probability(model, "stranger", "vreg", FRI_T0, FRI_T1)
    p_hi = visit_probability(model, "stranger", "vreg", FRI_T0, FRI_T1,
                             affinity_percentile=0.99)
    assert 0.0 < p_lo < p_med < p_hi < 1.0
    # Real history beats the MF hint: the tilt is ignored on posteriors.
    assert (visit_probability(model, "reg", "vreg", FRI_T0, FRI_T1,
                              affinity_percentile=0.99)
            == visit_probability(model, "reg", "vreg", FRI_T0, FRI_T1))


def test_low_rate_underdispersed_prior_stays_centered_on_mean():
    """Long-tail venue: 8 users, one visit each, over ~15-16-week spans.
    Rates are homogeneous (~0.065/week), so the under-dispersion clip fires
    (alpha wants ALPHA_MAX) and beta = alpha/m would exceed BETA_MAX. The
    clip must preserve the prior mean m — before the fix it silently became
    ALPHA_MAX/BETA_MAX = 0.25 (~4x), and P(>= 1 visit next week) for a real
    visitor came out ~0.21 instead of the honest ~0.06."""
    rows = [(f"u{k}", "vlow", NOW - 16 * WEEK + timedelta(days=k))
            for k in range(8)]
    model = fit_propensity(rows, NOW, window_weeks=20)
    a_v, b_v = model["venue_prior"]["vlow"]
    spans = [model["span_weeks"][f"u{k}"] for k in range(8)]
    m_emp = float(np.mean([1.0 / t for t in spans]))
    # beta hits its cap, alpha is rescaled with it: mean stays at m.
    assert b_v == 200.0
    assert a_v / b_v == pytest.approx(m_emp, rel=1e-9)
    assert a_v / b_v < 0.08                      # NOT the fabricated 0.25
    # Warm user, full calendar week: the honest ~0.06, not ~0.21.
    p_week = visit_probability(model, "u0", "vlow", NOW, NOW + WEEK)
    a_post, b_post = model["per_pair"][("u0", "vlow")]
    assert p_week == pytest.approx(1.0 - (b_post / (b_post + 1.0)) ** a_post)
    assert 0.03 < p_week < 0.10


def test_expected_visitors_ranking_filters_limit():
    model = fit_propensity(_vreg_rows(), NOW)
    ranked = expected_visitors(model, "vreg", FRI_T0, FRI_T1)
    ids = [u for u, _ in ranked]
    ps = [p for _, p in ranked]
    assert set(ids) == {"fan", "reg", "casual", "half", "once"}
    assert ids[0] == "fan" and ids[1] == "reg"
    assert ps == sorted(ps, reverse=True)
    assert all(0.0 < p <= 1.0 for p in ps)
    # min_p filters the one-time visitor out.
    strict = expected_visitors(model, "vreg", FRI_T0, FRI_T1, min_p=0.3)
    assert "once" not in [u for u, _ in strict]
    # limit truncates after ranking.
    top2 = expected_visitors(model, "vreg", FRI_T0, FRI_T1, limit=2)
    assert [u for u, _ in top2] == ["fan", "reg"]
    # Explicit user_ids restrict the scan; history-less ids are skipped.
    subset = expected_visitors(model, "vreg", FRI_T0, FRI_T1,
                               user_ids=["once", "reg", "ghost"])
    assert [u for u, _ in subset] == ["reg", "once"]
    # Unknown venue: nothing to scan.
    assert expected_visitors(model, "nowhere", FRI_T0, FRI_T1) == []
