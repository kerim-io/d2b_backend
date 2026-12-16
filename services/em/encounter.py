"""Supervised encounter model — P(pair meets within a horizon).

The matching model (services/matching.py) scores P(follow | the pair meets);
answering "who is this user MOST LIKELY TO CONNECT WITH" also needs the
missing factor P(meet). This module learns it, supervised on the exact
co-presence ground truth matching.py already computes: two users count as
co-present when their check-in intervals at the same place_id overlap by at
least OVERLAP_MIN_S (15 minutes).

Model, precisely: for an unordered pair (i, j) and a horizon of H days after
a reference time T,

    Y_ij = 1[ i and j are co-present at least once within (T, T + H] ]
    Y_ij ~ Bernoulli(sigmoid(w . z_ij + b))

where z_ij is the standardized FIXED five-feature vector built by
`encounter_features` from pre-T data only:

    0. shared_venue_mass        log1p of sum_v min(w_i(v), w_j(v)) over the
                                users' CHECK-IN-ONLY venue mass (weight 1.0
                                per check-in, recency-decayed with half-life
                                MASS_HALF_LIFE_DAYS, dimensionless) — fit
                                and serve must use this same construction
    1. mode_distance_m          log1p of the haversine distance in meters
                                between the users' primary location modes
                                (fallback: activity centroids; missing ->
                                MODE_DISTANCE_DEFAULT_M = 30 km)
    2. tie_strength             matching-style social tie: 0 none, 0.35
                                one-way follow, 1.0 mutual, 1.5 close friend
    3. graph_sim                cosine of the NetMF user embeddings from
                                services/recommendations, in [-1, 1]
                                (0 when embeddings are unavailable)
    4. copresence_history_count log1p of the number of past co-presence
                                events between the pair

(w, b) are fit by MAP logistic regression mirroring
services.recommendations._fit_logistic (gradient descent on mean
cross-entropy + (l2/2)||w||^2, bias unregularized), extended with an
optional per-row sample weight in the same pattern as
services.em.laplace.logistic_laplace_cov.

Assumptions the model makes, explicitly:
  - Pairs are independent Bernoullis. Co-presence events actually share
    venue occupancy (if i meets j and j meets k at the same table, i-k is
    correlated); the logistic ignores that.
  - Stationarity over the horizon: the pre-T features are treated as
    predictive of the whole (T, T+H] window.
  - The logistic link with a fixed global (w, b): no per-user random
    effects — a user's overall going-out rate enters only through the
    features above.

CANDIDATE-SET SELECTION BIAS (build_training_set): candidate pairs are only
those with any shared pre-split venue mass or a social tie as of the split.
The fitted probability is therefore P(meet within horizon | pair already has
some venue overlap or tie), NOT the unconditional P(meet) over all user
pairs — the training base rate is far above the all-pairs base rate, and
pairs with no shared history are simply invisible to the model. Serving must
apply the same candidate rule and treat off-candidate pairs as "no estimate"
(honest fallback), never score them with this model.

Time-split honesty: build_training_set computes both check-in-derived
features (shared venue mass, co-presence history) strictly from the
pre-split portion of the rows — intervals are clipped at split_ts — while
labels come only from co-presence inside (split_ts, split_ts + horizon].
The caller-provided pair_feature_fn must likewise close over pre-split
state (ties/modes/embeddings as of the split) for the remaining features.

Thin data returns honest fallbacks: fewer than MIN_POSITIVES positive pairs
(or no negatives at all) -> fit_encounter returns None and the caller keeps
whatever it was doing; nothing is fabricated. Served probabilities are
clipped to [P_MIN, P_MAX] — a co-presence forecast is never certain.

Diagnostics: the returned model dict carries objective_path (the full-data
regularized mean cross-entropy per epoch — monotone non-increasing for the
small step size used) and auc_train. numpy only.
"""

import logging
import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable, Optional

import numpy as np

from services.em.matching_em import _rank_auc

logger = logging.getLogger(__name__)

# Co-presence rule — MUST mirror services.matching (same ground truth):
OVERLAP_MIN_S = 15 * 60        # >= 15 min at the same place_id counts as co-presence
DEFAULT_STAY_S = 4 * 3600      # open-ended check-ins assumed 4h
MAX_ACTIVE_SWEEP = 50          # cap concurrent intervals per venue sweep

MODE_DISTANCE_DEFAULT_M = 30_000.0   # unknown-mode fallback distance (m)
MASS_HALF_LIFE_DAYS = 30.0     # recency half-life for pre-split venue mass,
                               # mirrors recommendations.RECENCY_HALF_LIFE_DAYS
MAX_VENUE_USERS_FOR_PAIRS = 50  # cap pair enumeration at busy venues (top mass)

N_FEATURES = 5
MIN_POSITIVES = 30             # fewer positive pairs -> no model (honest None)
P_MIN, P_MAX = 1e-4, 0.95      # served probability clip

LOGISTIC_EPOCHS = 300
LOGISTIC_LR = 0.1


def _epoch(t) -> float:
    """Coerce a datetime (naive treated as UTC) or epoch-seconds number."""
    if isinstance(t, datetime):
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.timestamp()
    return float(t)


# ---------------------------------------------------------------- features


def encounter_features(
    shared_venue_mass: float,
    mode_distance_m: Optional[float],
    tie_strength: float,
    graph_sim: Optional[float],
    copresence_history_count: float,
) -> np.ndarray:
    """The FIXED feature vector both fit and serve use. Units:

    shared_venue_mass:        >= 0, check-in-only decayed-mass scale —
                              sum over venues of min(w_i(v), w_j(v));
                              stored as log1p(mass).
    mode_distance_m:          meters between primary location modes; None or
                              non-finite -> MODE_DISTANCE_DEFAULT_M;
                              stored as log1p(meters).
    tie_strength:             0 / 0.35 (one-way) / 1.0 (mutual) / 1.5
                              (close friend); stored raw.
    graph_sim:                NetMF embedding cosine in [-1, 1]; None or
                              non-finite -> 0.0; stored clipped.
    copresence_history_count: past co-presence events (count);
                              stored as log1p(count).

    Never raises on missing inputs.
    """
    mass = float(shared_venue_mass) if shared_venue_mass is not None else 0.0
    if not math.isfinite(mass):
        mass = 0.0
    d = float(mode_distance_m) if mode_distance_m is not None else MODE_DISTANCE_DEFAULT_M
    if not math.isfinite(d):
        d = MODE_DISTANCE_DEFAULT_M
    tie = float(tie_strength) if tie_strength is not None else 0.0
    if not math.isfinite(tie):
        tie = 0.0
    sim = float(graph_sim) if graph_sim is not None else 0.0
    if not math.isfinite(sim):
        sim = 0.0
    cnt = float(copresence_history_count) if copresence_history_count is not None else 0.0
    if not math.isfinite(cnt):
        cnt = 0.0
    return np.array([
        math.log1p(max(mass, 0.0)),
        math.log1p(max(d, 0.0)),
        max(tie, 0.0),
        min(max(sim, -1.0), 1.0),
        math.log1p(max(cnt, 0.0)),
    ], dtype=np.float64)


# ---------------------------------------------------------------- fit


def _fit_logistic(F: np.ndarray, y: np.ndarray, epochs=LOGISTIC_EPOCHS,
                  lr=LOGISTIC_LR, l2=1e-3, sample_weight=None):
    """MAP logistic regression on standardized features — the same gradient
    descent as services.recommendations._fit_logistic, with an optional
    per-row weight (the laplace-module pattern) and an objective path."""
    n = F.shape[0]
    sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw_sum = max(float(sw.sum()), 1e-12)
    w = np.zeros(F.shape[1])
    b = 0.0
    objective_path = []
    for _ in range(epochs):
        z = np.clip(F @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        ce = -(y * np.log(np.clip(p, 1e-12, None))
               + (1 - y) * np.log(np.clip(1 - p, 1e-12, None)))
        objective_path.append(float((sw @ ce) / sw_sum + 0.5 * l2 * float(w @ w)))
        g = sw * (p - y)
        w -= lr * (F.T @ g / sw_sum + l2 * w)
        b -= lr * float(g.sum()) / sw_sum
    return w, b, objective_path


def fit_encounter(pairs_features, labels, l2: float = 1e-3) -> Optional[dict]:
    """Fit the encounter logistic on (features_list, labels) from
    build_training_set. Standardizes features, fits by gradient descent,
    reports training AUC.

    Returns {'w', 'b', 'feat_mean', 'feat_std', 'auc_train', 'n_pos', 'n',
    'objective_path'} or None when there are fewer than MIN_POSITIVES
    positive pairs (or no negatives) — thin data yields no model, never a
    fabricated one.
    """
    if pairs_features is None or len(pairs_features) == 0:
        logger.info("Encounter fit skipped: no candidate pairs")
        return None
    F = np.asarray(pairs_features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] != y.shape[0]:
        logger.warning("Encounter fit skipped: features/labels shape mismatch")
        return None
    n = F.shape[0]
    n_pos = int(y.sum())
    if n_pos < MIN_POSITIVES or n_pos == n:
        logger.info(
            f"Encounter fit skipped: {n_pos} positives of {n} pairs "
            f"(need >= {MIN_POSITIVES} positives and >= 1 negative)"
        )
        return None

    feat_mean = F.mean(axis=0)
    feat_std = np.maximum(F.std(axis=0), 1e-6)
    Fz = (F - feat_mean) / feat_std
    w, b, objective_path = _fit_logistic(Fz, y, l2=l2)

    scores = 1.0 / (1.0 + np.exp(-np.clip(Fz @ w + b, -30, 30)))
    auc_train = _rank_auc(scores, y)
    logger.info(
        f"Encounter model: {n} pairs ({n_pos} positive), "
        f"auc_train={auc_train:.3f}, objective "
        f"{objective_path[0]:.4f} -> {objective_path[-1]:.4f}"
    )
    return {
        "w": w,
        "b": float(b),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "auc_train": float(auc_train),
        "n_pos": n_pos,
        "n": n,
        "objective_path": objective_path,
    }


def encounter_probability(model: dict, features) -> float:
    """P(pair co-present within the horizon) for one encounter_features row,
    under a fit_encounter model. Clipped to [P_MIN, P_MAX] — the model is
    never allowed to be certain either way."""
    f = np.asarray(features, dtype=np.float64)
    fz = (f - model["feat_mean"]) / model["feat_std"]
    z = float(fz @ model["w"] + model["b"])
    p = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
    return min(max(p, P_MIN), P_MAX)


# ---------------------------------------------------------------- training set


def _copresence_events(intervals_by_place: dict) -> dict:
    """Per-venue interval-overlap sweep — the same rule as the co-presence
    sweep in services.matching._fit. intervals_by_place: place_id ->
    [(user, start_s, end_s)]. Returns unordered pair -> [overlap-start ts]."""
    events: dict[tuple, list] = defaultdict(list)
    for _place_id, ivs in intervals_by_place.items():
        ivs.sort(key=lambda x: x[1])
        active: list = []
        for (u, s, e) in ivs:
            active = [(v, vs, ve) for (v, vs, ve) in active if ve > s][-MAX_ACTIVE_SWEEP:]
            for (v, vs, ve) in active:
                if v == u:
                    continue
                overlap = min(e, ve) - max(s, vs)
                if overlap >= OVERLAP_MIN_S:
                    events[(min(u, v), max(u, v))].append(max(s, vs))
            active.append((u, s, e))
    return events


def build_training_set(
    checkin_rows,
    split_ts,
    pair_feature_fn: Callable,
    horizon_days: int = 30,
    ties: Optional[dict] = None,
):
    """Time-split training set for fit_encounter.

    checkin_rows: iterable of (user_id, place_id, checked_in_at,
        checked_out_at) — the raw['checkins'] shape services.matching loads;
        timestamps may be datetimes (naive = UTC) or epoch seconds; a None
        checkout is assumed a DEFAULT_STAY_S stay.
    split_ts:     the reference time T (datetime or epoch seconds).
    pair_feature_fn(i, j, shared_venue_mass, copresence_history_count)
                  -> np.ndarray | None: builds the full encounter_features
        row for the pair, merging the two pre-split check-in quantities this
        builder computed with the caller's tie / mode-distance / embedding
        state, which MUST be as of split_ts. Return None to skip the pair.
        Called once per candidate in sorted pair order, so the k-th non-None
        return is row k of the output.
    ties:         optional user_id -> {other_id: strength} adjacency (the
        recommendations-model ties shape, as of split_ts) that widens the
        candidate set to socially-tied pairs with no shared venue yet.

    Candidate pairs = pairs with any shared pre-split venue mass, plus tied
    pairs — see the module docstring for the selection bias this induces.
    Labels: 1 iff the pair is co-present (>= OVERLAP_MIN_S overlap at the
    same place_id, the matching.py rule) within (split_ts, split_ts +
    horizon_days] — intervals are clipped to the label window first, so at
    least OVERLAP_MIN_S of shared presence must fall INSIDE the window (a
    co-presence straddling the split counts only via its post-split part).
    Feature inputs are computed ONLY from data before split_ts: intervals
    are clipped at the split, and the venue mass is recency-decayed with
    half-life MASS_HALF_LIFE_DAYS as of the split (checkin weight 1.0 — the
    R_sparse check-in scale).

    Returns (features_list, labels).
    """
    split = _epoch(split_ts)
    horizon_end = split + float(horizon_days) * 86400.0

    label_intervals: dict[str, list] = defaultdict(list)
    pre_intervals: dict[str, list] = defaultdict(list)
    pre_mass: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for row in checkin_rows:
        user_id, place_id, cin, cout = row[0], row[1], row[2], row[3]
        if not place_id or cin is None:
            continue
        s = _epoch(cin)
        e = _epoch(cout) if cout is not None else s + DEFAULT_STAY_S
        if e <= s:
            e = s + OVERLAP_MIN_S
        # label side: only the part of the stay inside (split, horizon_end]
        s_lab, e_lab = max(s, split), min(e, horizon_end)
        if e_lab > s_lab:
            label_intervals[place_id].append((user_id, s_lab, e_lab))
        if s < split:
            age_days = (split - s) / 86400.0
            pre_mass[user_id][place_id] += 0.5 ** (age_days / MASS_HALF_LIFE_DAYS)
            e_pre = min(e, split)   # only the pre-split portion is knowable at T
            if e_pre > s:
                pre_intervals[place_id].append((user_id, s, e_pre))

    copresence_pre = {
        pair: len(evts) for pair, evts in _copresence_events(pre_intervals).items()
    }
    label_pos = set(_copresence_events(label_intervals))

    # ---- candidates: shared pre-split venue mass OR social tie ----
    users_by_place: dict[str, list] = defaultdict(list)
    for user_id, venues in pre_mass.items():
        for place_id, w in venues.items():
            users_by_place[place_id].append((w, user_id))
    candidates: set = set()
    for place_id, wu in users_by_place.items():
        if len(wu) > MAX_VENUE_USERS_FOR_PAIRS:
            wu = sorted(wu, reverse=True)[:MAX_VENUE_USERS_FOR_PAIRS]
        us = sorted(u for _, u in wu)
        for a in range(len(us)):
            for b in range(a + 1, len(us)):
                candidates.add((us[a], us[b]))
    if ties:
        for i, friends in ties.items():
            for j in friends:
                if i != j:
                    candidates.add((min(i, j), max(i, j)))

    features_list: list = []
    labels: list = []
    n_skipped = 0
    for (i, j) in sorted(candidates):
        venues_i = pre_mass.get(i, {})
        venues_j = pre_mass.get(j, {})
        shared_venue_mass = sum(
            min(venues_i[v], venues_j[v]) for v in venues_i.keys() & venues_j.keys()
        )
        f = pair_feature_fn(i, j, shared_venue_mass, copresence_pre.get((i, j), 0))
        if f is None:
            n_skipped += 1
            continue
        features_list.append(np.asarray(f, dtype=np.float64))
        labels.append(1.0 if (i, j) in label_pos else 0.0)

    logger.info(
        f"Encounter training set: {len(features_list)} candidate pairs "
        f"({int(sum(labels))} positive, {n_skipped} skipped by feature fn), "
        f"horizon={horizon_days}d"
    )
    return features_list, labels
