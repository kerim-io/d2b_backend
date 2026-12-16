"""Gamma-Poisson empirical-Bayes visit propensity per (user, venue).

Answers "who will be at venue v during [t0, t1), with what probability?"
from check-in histories alone — extending the bounce-invitee venue forecast
to habitual visitors. numpy only.

Probabilistic model
-------------------
For user u at venue v, the in-window visit count over T_u observed weeks is

    n_uv | lambda_uv ~ Poisson(lambda_uv * T_u)
    lambda_uv        ~ Gamma(alpha_v, beta_v)     (shape / RATE; mean a/b)

which is conjugate, so the posterior is

    lambda_uv | n_uv ~ Gamma(alpha_v + n_uv, beta_v + T_u).

T_u is the user's observed span: weeks from their first check-in ANYWHERE to
`now`, clipped to [MIN_SPAN_WEEKS, window_weeks]. Visit counts and
hour-of-week histograms use only check-ins inside the trailing
`window_weeks` window (stale habits age out), but an older first-seen still
counts as exposure time — a user around for a year with one recent visit is
a 1-per-window visitor, not a 1-per-week one.

Empirical-Bayes prior (moment matching)
---------------------------------------
Across the users with any history at v, the raw rates r_u = n_uv / T_u
satisfy E[r] = E[lambda] and, by the law of total variance with
Var(r_u | lambda) = lambda / T_u,  Var(r) = Var(lambda) + E[lambda]*E[1/T]:

    m = mean(r_u)
    v = sampleVar(r_u, ddof=1) - m * mean(1 / T_u)   (Poisson noise removed)
    alpha_v = m^2 / v,   beta_v = m / v              (clipped to sane ranges)

All clips are MEAN-PRESERVING: whenever beta = alpha / m falls outside
[BETA_MIN, BETA_MAX], beta is clipped and alpha rescaled to beta * m, so the
prior mean stays at m and only its strength is capped (a weaker prior at
the honest mean, never a strong prior at a fabricated one). Under-dispersion
(v <= 0) reads as homogeneous rates and clips to the strongest prior the
caps allow, centered on m. Guards: fewer than
MIN_USERS_VENUE_PRIOR users with history at v -> the global prior (the same
estimator pooled over ALL (u, v) pairs with n_uv >= 1); a degenerate global
-> FALLBACK_PRIOR = Gamma(0.5, 4.0), mean 0.125 visits/week, i.e. roughly
one visit per eight weeks. Note the truncation bias: priors are fit only on
users WITH history at the venue, so prior-only probabilities read as "if
this user behaved like a typical historical visitor" — sound for ranking,
optimistic in absolute level.

Window probability (negative-binomial survival)
-----------------------------------------------
A window [t0, t1) is converted to effective weeks

    w_eff = sum_b profile_uv[b] * coverage[b]

where coverage[b] counts how many times (fractional at the edges) the
window passes hour-of-week bucket b, and profile_uv is the mixture
0.5 * user_how + 0.5 * venue_how of hour-of-week distributions: the user's
own check-in histogram (all venues) and the venue's histogram over ALL its
check-ins, each Laplace-smoothed with HOW_LAPLACE pseudo-counts per bucket
and normalized to sum to 1 (a missing side drops out of the mix; both
missing -> uniform). Because each profile sums to 1, a full-calendar-week
window yields w_eff = (t1 - t0) / 1 week exactly. Marginalizing
Poisson(lambda * w_eff) over the Gamma posterior gives a negative-binomial
count, whose survival past zero is the closed form

    P(>= 1 visit in [t0, t1)) = 1 - (beta_post / (beta_post + w_eff)) ** alpha_post.

Cold start
----------
No (u, v) history -> prior-only P, optionally tilted by an affinity
multiplier a_uv = clip(2 * mf_score_rank_percentile, 0.25, 4.0) applied to
alpha. Scaling alpha scales the prior mean rate by a_uv at fixed per-week
exposure beta — a crude "this user is a_uv times as venue-prone as the
typical prior visitor" approximation (it also reshapes prior dispersion;
acceptable for ranking). With no MF score, the untilted prior is used.

Hour-of-week buckets are weekday()*24 + hour of the datetimes as given
(aware datetimes are converted to UTC first). The model only needs fit and
query times to share a convention; pass venue-local times everywhere for
local-night semantics.

The fit is closed-form (no iterative EM), so diagnostics are estimator
summaries in model['diag'] rather than an objective path.
"""

import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

HOURS_PER_WEEK = 168
SECONDS_PER_WEEK = 7 * 24 * 3600.0

# --- Observation span ---
MIN_SPAN_WEEKS = 1.0            # sub-week histories are all Poisson noise
DEFAULT_WINDOW_WEEKS = 16

# --- Empirical-Bayes prior guards ---
MIN_USERS_VENUE_PRIOR = 5       # thinner venues fall back to the global prior
MIN_PAIRS_GLOBAL_PRIOR = 5      # thinner data falls back to FALLBACK_PRIOR
FALLBACK_PRIOR = (0.5, 4.0)     # mean 0.125 visits/week ~ 1 visit / 8 weeks
ALPHA_MIN, ALPHA_MAX = 0.05, 50.0
BETA_MIN, BETA_MAX = 0.1, 200.0

# --- Hour-of-week profiles ---
# Tiny pseudo-count: keeps every bucket strictly positive without bleeding a
# weekly regular's mass across the week (0.002 * 168 = 0.336 total).
HOW_LAPLACE = 0.002

# --- Cold-start affinity tilt ---
AFFINITY_MULT_LO, AFFINITY_MULT_HI = 0.25, 4.0

_EPOCH = datetime(1970, 1, 1)   # Thursday 00:00 UTC -> hour-of-week 72
_EPOCH_HOW = 72


# ---------------------------------------------------------------- helpers


def _to_naive_utc(dt: datetime) -> datetime:
    """Normalize to naive UTC so aware and naive inputs compare safely."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _hour_of_week(dt: datetime) -> int:
    """Bucket index in [0, 168): Monday 00:00 -> 0, Sunday 23:00 -> 167."""
    return dt.weekday() * 24 + dt.hour


def _smoothed_distribution(counts: np.ndarray) -> np.ndarray:
    """Laplace-smoothed hour-of-week distribution (sums to 1)."""
    total = float(counts.sum()) + HOURS_PER_WEEK * HOW_LAPLACE
    return (counts + HOW_LAPLACE) / total


def _window_coverage(t0: datetime, t1: datetime) -> np.ndarray:
    """Hours of [t0, t1) landing in each hour-of-week bucket.

    Each full pass over a bucket-hour adds 1.0; edge hours contribute
    fractionally. A full-week window returns all-ones, so any profile that
    sums to 1 yields w_eff = (t1 - t0) / 1 week for whole weeks.
    """
    cov = np.zeros(HOURS_PER_WEEK)
    h0 = (t0 - _EPOCH).total_seconds() / 3600.0
    h1 = (t1 - _EPOCH).total_seconds() / 3600.0
    if h1 <= h0:
        return cov
    full_weeks = int((h1 - h0) // HOURS_PER_WEEK)
    if full_weeks:
        cov += float(full_weeks)
        h1 -= full_weeks * HOURS_PER_WEEK
    cells = np.arange(math.floor(h0), math.ceil(h1))
    if cells.size:
        overlap = np.clip(np.minimum(h1, cells + 1.0) - np.maximum(h0, cells),
                          0.0, 1.0)
        np.add.at(cov, (cells + _EPOCH_HOW) % HOURS_PER_WEEK, overlap)
    return cov


def _prior_from_moments(counts: np.ndarray,
                        spans: np.ndarray) -> Optional[tuple[float, float]]:
    """Moment-matched Gamma(alpha, beta) prior over per-user rates.

    r_u = n_u / T_u; m = mean(r), v = sampleVar(r) - m * mean(1/T) strips
    the expected Poisson sampling noise, leaving an estimate of Var(lambda).
    alpha = m^2/v, beta = m/v (rate parameterization). Under-dispersion
    clips v up to m^2/ALPHA_MAX (strong prior at m). The beta clip is
    mean-preserving: when alpha / m falls outside [BETA_MIN, BETA_MAX],
    beta is clipped and alpha rescaled to beta * m — clipping beta alone
    would silently move the prior mean to alpha/beta (0.25 visits/week for
    every under-dispersed venue with m < ALPHA_MAX/BETA_MAX, inflating
    served probabilities several-fold). Returns None when the estimate is
    unsound (fewer than 2 users, or zero mean rate).
    """
    if counts.size < 2:
        return None
    rates = counts / spans
    m = float(rates.mean())
    if m <= 0.0:
        return None
    v = float(rates.var(ddof=1)) - m * float((1.0 / spans).mean())
    v = max(v, m * m / ALPHA_MAX)
    alpha = float(np.clip(m * m / v, ALPHA_MIN, ALPHA_MAX))
    beta = alpha / m
    if not (BETA_MIN <= beta <= BETA_MAX):
        # Keep the prior centered on m: cap the exposure scale and rescale
        # the pseudo-count with it (weaker prior, honest mean).
        beta = float(np.clip(beta, BETA_MIN, BETA_MAX))
        alpha = beta * m
    return (alpha, beta)


def _profile(model: dict, user_id, place_id) -> np.ndarray:
    """0.5*user + 0.5*venue hour-of-week mixture; missing sides drop out."""
    u = model["user_how"].get(user_id)
    v = model["venue_how"].get(place_id)
    if u is not None and v is not None:
        return 0.5 * u + 0.5 * v
    if u is not None:
        return u
    if v is not None:
        return v
    return np.full(HOURS_PER_WEEK, 1.0 / HOURS_PER_WEEK)


# ---------------------------------------------------------------- public API


def fit_propensity(checkin_rows, now: datetime,
                   window_weeks: int = DEFAULT_WINDOW_WEEKS) -> dict:
    """Fit the Gamma-Poisson visit-propensity model from check-in rows.

    checkin_rows: iterable of (user_id, place_id, checked_in_at) tuples;
    aware datetimes are converted to UTC, naive ones taken as-is. Rows in
    the future of `now` are dropped; rows older than `window_weeks` only
    contribute to the user's first-seen span, not to counts or histograms.

    Fits strictly from the rows given — thin data degrades to the global
    prior and ultimately FALLBACK_PRIOR, never to fabricated numbers.

    Returns the model dict:
      per_pair      {(user_id, place_id): (alpha_post, beta_post)}
      venue_prior   {place_id: (alpha, beta)}   (global prior where thin)
      global_prior  (alpha, beta)
      user_how      {user_id: np.ndarray(168)}  smoothed, sums to 1
      venue_how     {place_id: np.ndarray(168)} smoothed, sums to 1
      span_weeks    {user_id: float}            observed weeks, clipped
      window_weeks, now, diag
    """
    now = _to_naive_utc(now)
    window_weeks = max(1, int(window_weeks))
    window_start = now - timedelta(weeks=window_weeks)

    first_seen: dict = {}
    in_window: list[tuple] = []
    n_rows = 0
    for user_id, place_id, ts in checkin_rows:
        n_rows += 1
        ts = _to_naive_utc(ts)
        if ts > now:
            continue                      # clock skew / future rows
        prev = first_seen.get(user_id)
        if prev is None or ts < prev:
            first_seen[user_id] = ts
        if ts >= window_start:
            in_window.append((user_id, place_id, ts))

    span_weeks = {
        u: float(np.clip((now - t).total_seconds() / SECONDS_PER_WEEK,
                         MIN_SPAN_WEEKS, float(window_weeks)))
        for u, t in first_seen.items()
    }

    pair_counts: dict = defaultdict(int)
    user_counts: dict = defaultdict(lambda: np.zeros(HOURS_PER_WEEK))
    venue_counts: dict = defaultdict(lambda: np.zeros(HOURS_PER_WEEK))
    for user_id, place_id, ts in in_window:
        pair_counts[(user_id, place_id)] += 1
        bucket = _hour_of_week(ts)
        user_counts[user_id][bucket] += 1.0
        venue_counts[place_id][bucket] += 1.0

    # Global prior over every (u, v) pair with any history.
    pair_items = list(pair_counts.items())
    global_prior = None
    if len(pair_items) >= MIN_PAIRS_GLOBAL_PRIOR:
        all_n = np.array([n for _, n in pair_items], dtype=float)
        all_t = np.array([span_weeks[u] for (u, _), _ in pair_items],
                         dtype=float)
        global_prior = _prior_from_moments(all_n, all_t)
    global_is_fallback = global_prior is None
    if global_prior is None:
        global_prior = FALLBACK_PRIOR

    # Per-venue priors across users with history at that venue.
    venue_pairs: dict = defaultdict(list)
    for (u, pid), n in pair_items:
        venue_pairs[pid].append((float(n), span_weeks[u]))
    venue_prior: dict = {}
    n_own_prior = 0
    for pid, pairs in venue_pairs.items():
        prior = None
        if len(pairs) >= MIN_USERS_VENUE_PRIOR:
            arr = np.asarray(pairs, dtype=float)
            prior = _prior_from_moments(arr[:, 0], arr[:, 1])
        if prior is None:
            prior = global_prior
        else:
            n_own_prior += 1
        venue_prior[pid] = prior

    per_pair = {}
    for (u, pid), n in pair_items:
        a_v, b_v = venue_prior[pid]
        per_pair[(u, pid)] = (a_v + float(n), b_v + span_weeks[u])

    model = {
        "per_pair": per_pair,
        "venue_prior": venue_prior,
        "global_prior": global_prior,
        "user_how": {u: _smoothed_distribution(c)
                     for u, c in user_counts.items()},
        "venue_how": {pid: _smoothed_distribution(c)
                      for pid, c in venue_counts.items()},
        "span_weeks": span_weeks,
        "window_weeks": window_weeks,
        "now": now,
        "diag": {
            "n_rows": n_rows,
            "n_rows_in_window": len(in_window),
            "n_pairs": len(per_pair),
            "n_users": len(span_weeks),
            "n_venues": len(venue_prior),
            "n_venues_own_prior": n_own_prior,
            "global_prior_is_fallback": global_is_fallback,
        },
    }
    logger.info(
        "visit propensity fit: %d rows (%d in %d-week window), %d pairs, "
        "%d venues (%d with own prior), global prior=(%.3f, %.3f)%s",
        n_rows, len(in_window), window_weeks, len(per_pair),
        len(venue_prior), n_own_prior, global_prior[0], global_prior[1],
        " [fallback]" if global_is_fallback else "")
    return model


def effective_weeks(model: dict, user_id, place_id,
                    t0: datetime, t1: datetime) -> float:
    """Profile-weighted effective weeks [t0, t1) exposes for this pair.

    A full-calendar-week window returns exactly (t1 - t0) / 1 week;
    additive over adjacent windows. Diagnostic companion to
    visit_probability.
    """
    t0, t1 = _to_naive_utc(t0), _to_naive_utc(t1)
    if t1 <= t0:
        return 0.0
    return float(_profile(model, user_id, place_id) @ _window_coverage(t0, t1))


def visit_probability(model: dict, user_id, place_id,
                      t0: datetime, t1: datetime,
                      affinity_percentile: Optional[float] = None) -> float:
    """P(user makes >= 1 visit to place_id during [t0, t1)).

    Uses the (user, venue) posterior when history exists (the affinity
    tilt is ignored there — real evidence beats an MF hint). Otherwise the
    venue prior (global where thin), with alpha scaled by
    clip(2 * affinity_percentile, 0.25, 4.0) when a percentile is given.
    Empty or inverted windows return 0.0.
    """
    w_eff = effective_weeks(model, user_id, place_id, t0, t1)
    if w_eff <= 0.0:
        return 0.0
    posterior = model["per_pair"].get((user_id, place_id))
    if posterior is not None:
        alpha, beta = posterior
    else:
        alpha, beta = model["venue_prior"].get(place_id, model["global_prior"])
        if affinity_percentile is not None:
            alpha *= float(np.clip(2.0 * float(affinity_percentile),
                                   AFFINITY_MULT_LO, AFFINITY_MULT_HI))
    p = 1.0 - (beta / (beta + w_eff)) ** alpha
    return float(min(max(p, 0.0), 1.0))


def expected_visitors(model: dict, place_id, t0: datetime, t1: datetime,
                      user_ids=None, min_p: float = 0.05,
                      limit: int = 100) -> list[tuple]:
    """Rank users by P(>= 1 visit to place_id during [t0, t1)).

    History-based by design: only users with a (user, place_id) posterior
    are scored — cold-start candidates are the caller's job via
    visit_probability with an affinity percentile. `user_ids`, when given,
    restricts the scan (order-preserving dedupe; unknown users skipped).
    Returns [(user_id, p)] with p >= min_p, sorted by p descending with the
    stringified user id as a deterministic tie-break, truncated to `limit`.
    """
    with_history = {u for (u, pid) in model["per_pair"] if pid == place_id}
    if user_ids is None:
        candidates = with_history
    else:
        candidates = [u for u in dict.fromkeys(user_ids) if u in with_history]
    scored = []
    for u in candidates:
        p = visit_probability(model, u, place_id, t0, t1)
        if p >= min_p:
            scored.append((u, p))
    scored.sort(key=lambda pair: (-pair[1], str(pair[0])))
    return scored[:max(0, int(limit))]
