"""Read-only admin introspection over the fitted matching / recommendation /
forecast models. Pure functions: models in, plain dicts out — no DB, no
fabrication; fields the models cannot support are None.

Everything here is a transparent re-expression of what the fitted models
already computed: posteriors via pair_posterior/match_pair, suggestions via
recommend_for_user, and the pair story / venue score re-derive the exact
serving math (parameter resolution included) so the decomposition sums are
testable against the originals. Constants are imported from the model
modules, never copied.
"""

import logging
import math
import time
from datetime import datetime, timezone
from typing import Optional

from services import matching
from services import recommendations as recs
from services.em.visit_propensity import expected_visitors
from services.matching import (
    DECAY_DAYS,
    EVIDENCE,
    IDEA_BOOST,
    MAG_VAR_SCALE,
    PRIOR_VAR,
    TAU,
    UNCERTAIN_SD,
    W_GRAPH,
    W_KAPPA,
    W_MAG,
    W_TASTE,
    MatchingModel,
    _decay,
    _embedding_sims,
    _phi,
    connect_probability,
    match_pair,
    pair_posterior,
    trait_compat,
)
from services.matching import _reasons as _matching_reasons
from services.recommendations import (
    FEATURE_NAMES,
    UNCERTAIN_LOGIT_STD,
    RecommendationModel,
    _features,
    _haversine_m,
    _moe_moderated,
    _ppr_venue_scores,
    moderated_prob,
    moe_score,
    predictive_logit_var,
    recommend_for_user,
)
from services.recommendations import _reasons as _recsys_reasons

logger = logging.getLogger(__name__)

MAX_PAIR_EVENTS = 50    # per-direction event list cap in the pair story
MAX_PREDICTED_REGULARS = 50  # habitual-visitor list cap per venue forecast

# What the encounter probability is conditioned on (see the candidate-set
# selection-bias note in services/em/encounter.py's docstring) — served
# verbatim with every pair story so the admin UI can label p_meet honestly.
ENCOUNTER_CAVEAT = (
    "candidate-set conditioning: P(meet | prior venue overlap or tie)"
)

_SORT_KEYS = {"mutual": "p_mutual", "outgoing": "p_out", "incoming": "p_in"}


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


# ---------------------------------------------------------------- status


def matching_status(m: MatchingModel) -> dict:
    """Full transparency block for the matching model: fitted counts, prior
    constants, default vs EM-learned parameters, evidence-table state."""
    event_counts: dict[str, int] = {}
    for events in m.evidence.values():
        for etype, _t in events:
            event_counts[etype] = event_counts.get(etype, 0) + 1

    table = getattr(m, "evidence_table", None)
    cal_weights = getattr(m, "cal_weights", None)
    cal_b = getattr(m, "cal_b", None)

    evidence_table = []
    for etype in sorted(EVIDENCE):
        default_y, default_sigma = EVIDENCE[etype]
        learned_y = learned_sigma = None
        if table is not None and etype in table:
            learned_y, learned_sigma = table[etype]
        evidence_table.append({
            "event_type": etype,
            "default_y": default_y,
            "default_sigma": default_sigma,
            "learned_y": learned_y,
            "learned_sigma": learned_sigma,
            "event_count": event_counts.get(etype, 0),
        })

    return {
        "built_at": _iso_utc(m.built_at),
        "age_seconds": time.time() - m.built_at,
        "ttl_seconds": matching.MODEL_TTL_SECONDS,
        "counts": {
            "evidenced_pairs": len(m.evidence),
            "users_following": len(m.following),
            "follow_edges": sum(len(s) for s in m.following.values()),
            "users_with_traits": len(m.traits),
            "idea_pairs": len(m.idea_pairs),
            "venue_ideas": len(m.venue_ideas),
            "users_with_magnetism": len(m.magnetism_z),
            "copresence_users": len(m.copresence_partners),
        },
        "prior_constants": {
            "tau": TAU,
            "prior_var": PRIOR_VAR,
            "mag_var_scale": MAG_VAR_SCALE,
            "decay_days": DECAY_DAYS,
            "idea_boost": IDEA_BOOST,
            "uncertain_sd": UNCERTAIN_SD,
        },
        "intercept": {
            "default": m.b,
            "learned": cal_b,
            "active": "learned" if cal_b is not None else "default",
        },
        "weights": {
            "default": {"taste": W_TASTE, "graph": W_GRAPH,
                        "kappa": W_KAPPA, "magnetism": W_MAG},
            "learned": ({"taste": cal_weights[0], "graph": cal_weights[1],
                         "kappa": cal_weights[2], "magnetism": cal_weights[3]}
                        if cal_weights else None),
            "active": "learned" if cal_weights else "default",
        },
        "calibration": {"active": table is not None},
        "evidence_table": evidence_table,
    }


def recsys_status(r: RecommendationModel) -> dict:
    """Full transparency block for the recommendation model: counts, factor
    shapes, active ranker weights, Laplace/MoE state, signal weights, offline
    eval metrics — nulls wherever a component was not learned."""
    moe = None
    if r.moe is not None:
        moe = {
            "experts": len(r.moe["pi"]),
            "pi": [float(x) for x in r.moe["pi"]],
            "laplace": r.moe_covs is not None,
        }

    signal_weights = None
    raw_sw = getattr(r, "signal_weights", None)
    if raw_sw is not None:
        signal_weights = {
            "learned": bool(getattr(r, "signal_weights_learned", False)),
            "weights": {k: float(v) for k, v in raw_sw.items()},
        }

    n_ranker_w = min(len(FEATURE_NAMES), len(r.ranker_w))
    return {
        "built_at": _iso_utc(r.built_at),
        "age_seconds": time.time() - r.built_at,
        "ttl_seconds": recs.MODEL_TTL_SECONDS,
        "counts": {
            "users": len(r.user_index),
            "venues": len(r.venue_ids),
            "interactions": r.n_interactions,
            "users_with_location_modes": len(r.location_modes),
            "users_with_centroid": len(r.centroids),
            "ties_users": len(r.ties),
        },
        "mf": {
            "factors": int(r.X.shape[1]) if r.X.ndim == 2 else 0,
            "user_rows": int(r.X.shape[0]),
            "venue_rows": int(r.Y.shape[0]),
        },
        "graph": {
            "dim": int(r.G.shape[1]) if r.G.ndim == 2 else 0,
            "ppr_nodes": int(r.W_joint.shape[0]) if r.W_joint is not None else None,
        },
        "ranker": {
            "learned": bool(r.ranker_learned),
            "feature_names": list(FEATURE_NAMES),
            "weights": {FEATURE_NAMES[i]: float(r.ranker_w[i])
                        for i in range(n_ranker_w)},
            "bias": float(r.ranker_b),
            "laplace": r.ranker_cov is not None,
            "moe": moe,
        },
        "signal_weights": signal_weights,
        "metrics": r.metrics,
    }


def encounter_status(m: MatchingModel) -> dict:
    """Transparency block for the encounter extension. Fit diagnostics come
    verbatim from the fitted model dict and are null when no model was fit
    (thin data / flag off / fit failure). rho and rho_remote are measured on
    every fit regardless of the encounter fit (they feed
    connect_probability's remote channel), so they are always real
    measurements, as is the configured horizon."""
    enc = getattr(m, "encounter", None)
    return {
        "active": enc is not None,
        "auc_train": float(enc["auc_train"]) if enc is not None else None,
        "n_pos": int(enc["n_pos"]) if enc is not None else None,
        "n": int(enc["n"]) if enc is not None else None,
        "horizon_days": int(getattr(m, "encounter_horizon_days",
                                    matching.ENCOUNTER_HORIZON_DAYS)),
        "rho": float(getattr(m, "rho", 0.0)),
        "rho_remote": float(getattr(m, "rho_remote", 0.0)),
    }


def propensity_status(r: RecommendationModel) -> dict:
    """Transparency block for the Gamma-Poisson visit-propensity model —
    verbatim fit diagnostics (model['diag'] / top-level keys), all null when
    the model was not fitted."""
    prop = getattr(r, "propensity", None)
    if prop is None:
        return {"active": False, "n_pairs": None, "n_venues_own_prior": None,
                "global_prior": None, "window_weeks": None}
    return {
        "active": True,
        "n_pairs": int(prop["diag"]["n_pairs"]),
        "n_venues_own_prior": int(prop["diag"]["n_venues_own_prior"]),
        "global_prior": {"alpha": float(prop["global_prior"][0]),
                         "beta": float(prop["global_prior"][1])},
        "window_weeks": int(prop["window_weeks"]),
    }


# ---------------------------------------------------------------- ask #1


def ranked_connections(m: MatchingModel, viewer: int, candidates: list,
                       now_ts: Optional[float] = None,
                       exclude_followed: bool = False,
                       sort: str = "mutual",
                       recsys: Optional[RecommendationModel] = None,
                       horizon_days: Optional[int] = None) -> list:
    """Score EVERY candidate against the viewer with the full posterior.

    Unlike rank_people this keeps already-followed users (the admin wants the
    model's view of existing edges too) unless exclude_followed is set, and
    exposes both directed posteriors, not just the mutual probability.

    When the encounter model is fitted, every row also carries p_meet and
    p_connect (the directed viewer->candidate composed probability) from
    connect_probability, computed with ONE horizon shared across the whole
    request (the fitted horizon unless horizon_days overrides it); both are
    None for off-candidate pairs and whenever the encounter model is absent.
    sort="connect" ranks by p_connect (None-estimates last); with no
    encounter model it falls back to the mutual sort — the caller notes the
    fallback."""
    now_ts = now_ts if now_ts is not None else time.time()
    already = m.following.get(viewer, set())
    enc_active = getattr(m, "encounter", None) is not None
    horizon = int(horizon_days if horizon_days is not None
                  else getattr(m, "encounter_horizon_days",
                               matching.ENCOUNTER_HORIZON_DAYS))

    out = []
    for j in candidates:
        if j == viewer:
            continue
        already_follows = j in already
        if exclude_followed and already_follows:
            continue
        pair = match_pair(m, viewer, j, now_ts)
        fwd = pair["_detail"]["i_to_j"]
        rev = pair["_detail"]["j_to_i"]
        connect = (connect_probability(m, recsys, viewer, j,
                                       horizon_days=horizon)
                   if enc_active else None)
        out.append({
            "user_id": j,
            "p_out": pair["p_i_to_j"],
            "p_in": pair["p_j_to_i"],
            "p_mutual": pair["match_probability"],
            "p_meet": connect["p_meet"] if connect is not None else None,
            "p_connect": (connect["p_connect_directed"]
                          if connect is not None else None),
            "mu_out": fwd["mu"],
            "sd_out": fwd["sd"],
            "mu_in": rev["mu"],
            "sd_in": rev["sd"],
            "uncertain": fwd["sd"] > UNCERTAIN_SD,
            "already_follows": already_follows,
            "follows_back": viewer in m.following.get(j, set()),
            "reasons": pair["reasons"],
        })

    if sort == "connect" and enc_active:
        out.sort(key=lambda row: (row["p_connect"] is None,
                                  -(row["p_connect"] or 0.0),
                                  row["user_id"]))
    else:
        key = _SORT_KEYS["mutual" if sort == "connect" else sort]
        out.sort(key=lambda row: (-row[key], row["user_id"]))
    return out


# ---------------------------------------------------------------- ask #2


def _directed_story(m: MatchingModel, i: int, j: int, now_ts: float) -> dict:
    """Transparent recomputation of pair_posterior(m, i, j): the same
    parameter resolution (EM table/weights/intercept when calibrated), the
    prior decomposed into named components, and the evidence log with each
    event's decay and per-type aggregate shifts. mu/sd/p must equal
    pair_posterior's to numerical precision (pinned by tests)."""
    table = getattr(m, "evidence_table", None) or EVIDENCE
    w_t, w_g, w_k, w_m = getattr(m, "cal_weights", None) or (W_TASTE, W_GRAPH, W_KAPPA, W_MAG)
    b = getattr(m, "cal_b", None)
    if b is None:
        b = m.b

    taste, graph = _embedding_sims(m, i, j)
    kappa = trait_compat(m.traits.get(i), m.traits.get(j))
    mag_z = m.magnetism_z.get(j, 0.0)
    idea_value = 1.0 if (i, j) in m.idea_pairs else 0.0

    components = [
        {"name": "taste", "value": taste, "weight": w_t, "contribution": w_t * taste},
        {"name": "graph", "value": graph, "weight": w_g, "contribution": w_g * graph},
        {"name": "kappa", "value": kappa, "weight": w_k, "contribution": w_k * kappa},
        {"name": "magnetism", "value": mag_z, "weight": w_m, "contribution": w_m * mag_z},
        {"name": "idea", "value": idea_value, "weight": IDEA_BOOST,
         "contribution": IDEA_BOOST * idea_value},
    ]
    mu0 = b + sum(c["contribution"] for c in components)
    widening = MAG_VAR_SCALE * m.magnetism_var.get(j, 0.0)
    var0 = PRIOR_VAR + widening

    all_events = sorted(m.evidence.get((i, j), []), key=lambda e: e[1], reverse=True)
    lam = 1.0 / var0
    num = mu0 / var0
    by_type: dict[str, dict] = {}
    events = []
    for etype, t in all_events:
        y, sigma = table[etype]
        d = _decay(now_ts - t)
        lam += d / (sigma * sigma)
        num += d * y / (sigma * sigma)
        agg = by_type.setdefault(etype, {
            "event_type": etype, "count": 0, "y": y, "sigma": sigma,
            "total_decay": 0.0, "mean_shift": 0.0, "precision_added": 0.0,
        })
        agg["count"] += 1
        agg["total_decay"] += d
        agg["mean_shift"] += d * y / (sigma * sigma)
        agg["precision_added"] += d / (sigma * sigma)
        events.append({
            "event_type": etype,
            "ts": _iso_utc(t),
            "age_days": (now_ts - t) / 86400.0,
            "decay": d,
            "y": y,
            "sigma": sigma,
        })

    mu = num / lam
    sd = math.sqrt(1.0 / lam)
    p = 1.0 - _phi((TAU - mu) / sd)

    return {
        "p": p,
        "mu": mu,
        "sd": sd,
        "uncertain": sd > UNCERTAIN_SD,
        "prior": {
            "mu0": mu0,
            "var0": var0,
            "sd0": math.sqrt(var0),
            "intercept_b": b,
            "components": components,
            "magnetism_variance_widening": widening,
        },
        "evidence": {
            "n_events": len(all_events),
            "prior_precision": 1.0 / var0,
            "posterior_precision": lam,
            "by_type": list(by_type.values()),
            "events": events[:MAX_PAIR_EVENTS],
            "events_truncated": len(all_events) > MAX_PAIR_EVENTS,
        },
        "idea_reason": m.idea_pairs.get((i, j)),
    }


def pair_story(m: MatchingModel, i: int, j: int,
               now_ts: Optional[float] = None,
               recsys: Optional[RecommendationModel] = None) -> dict:
    """The full posterior story for one pair, both directions + mutual.

    Each directed story carries a `connect` block: the VERBATIM dict from
    matching.connect_probability for that direction at the fitted horizon
    (keys unrenamed), or None when the encounter model is absent or the pair
    is off-candidate for it. encounter_caveat states what p_meet is
    conditioned on (ENCOUNTER_CAVEAT — see services/em/encounter.py)."""
    now_ts = now_ts if now_ts is not None else time.time()
    pair = match_pair(m, i, j, now_ts)
    enc_active = getattr(m, "encounter", None) is not None
    horizon = int(getattr(m, "encounter_horizon_days",
                          matching.ENCOUNTER_HORIZON_DAYS))
    a_to_b = _directed_story(m, i, j, now_ts)
    b_to_a = _directed_story(m, j, i, now_ts)
    a_to_b["connect"] = (connect_probability(m, recsys, i, j,
                                             horizon_days=horizon)
                         if enc_active else None)
    b_to_a["connect"] = (connect_probability(m, recsys, j, i,
                                             horizon_days=horizon)
                         if enc_active else None)
    return {
        "p_mutual": pair["match_probability"],
        "reasons": pair["reasons"],
        "tau": TAU,
        "calibrated": getattr(m, "evidence_table", None) is not None,
        "encounter_model_active": enc_active,
        "encounter_caveat": ENCOUNTER_CAVEAT,
        "copresence_count": m.copresence_partners.get(i, {}).get(j, 0),
        "a_follows_b": j in m.following.get(i, set()),
        "b_follows_a": i in m.following.get(j, set()),
        "a_to_b": a_to_b,
        "b_to_a": b_to_a,
    }


# ---------------------------------------------------------------- per-user


def user_insights(m: MatchingModel, r: RecommendationModel, user_id: int,
                  suggestion_limit: int = 10) -> dict:
    """Everything both models know about one user, verbatim."""
    uid = user_id

    followers_count = sum(1 for s in m.following.values() if uid in s)
    evidence_pairs = sum(1 for (a, b) in m.evidence if a == uid or b == uid)
    in_matching = (
        uid in m.following or followers_count > 0 or evidence_pairs > 0
        or uid in m.traits or uid in m.magnetism_z
        or uid in m.copresence_partners
    )

    magnetism = None
    if uid in m.magnetism_z:
        magnetism = {"z": m.magnetism_z[uid],
                     "variance": m.magnetism_var.get(uid)}

    follow_ideas = [{"user_id": target, "reason": reason}
                    for (src, target), reason in m.idea_pairs.items() if src == uid]
    venue_ideas = [{"place_id": pid, "reason": reason}
                   for (src, pid), reason in m.venue_ideas.items() if src == uid]

    ui = r.user_index.get(uid)
    centroid = r.centroids.get(uid)

    return {
        "matching": {
            "in_model": in_matching,
            "magnetism": magnetism,
            "traits": m.traits.get(uid),
            "follow_ideas": follow_ideas,
            "venue_ideas": venue_ideas,
            "following_count": len(m.following.get(uid, set())),
            "followers_count": followers_count,
            "evidence_pairs": evidence_pairs,
            "copresence_partners": len(m.copresence_partners.get(uid, {})),
        },
        "recsys": {
            "in_model": uid in r.user_index,
            "centroid": ({"lat": centroid[0], "lng": centroid[1]}
                         if centroid is not None else None),
            "location_modes": r.location_modes.get(uid, []),
            "venues_interacted": (len(r.R_sparse.get(ui, {}))
                                  if ui is not None else 0),
            "tie_count": len(r.ties.get(uid, {})),
            "suggestions": recommend_for_user(r, uid, limit=suggestion_limit),
        },
    }


# ---------------------------------------------------------------- ask #4


def score_user_venue(r: RecommendationModel, user_id: int,
                     place_id: str) -> Optional[dict]:
    """One user x one venue through the EXACT recommend_for_user serving
    branch (standardization, Laplace-moderated single ranker, MoE override).
    Returns None when the venue is unknown to the model — the caller decides
    how to render that; nothing is invented."""
    vi = r.venue_index.get(place_id)
    if vi is None:
        return None

    ui = r.user_index.get(user_id)
    origin = r.centroids.get(user_id)
    ppr = _ppr_venue_scores(r, user_id)

    f = _features(r, user_id, ui, vi, origin, ppr)
    fz = (f - r.feat_mean) / r.feat_std if r.ranker_learned else f
    z = float(fz @ r.ranker_w + r.ranker_b)
    s2 = None
    if r.ranker_cov is not None:
        s2 = predictive_logit_var(fz, r.ranker_cov)
        score = moderated_prob(z, s2)
    else:
        score = 1.0 / (1.0 + math.exp(-max(min(z, 30), -30)))
    if r.moe is not None:
        try:
            if r.moe_covs is not None:
                score, s2 = _moe_moderated(r, fz, user_id)
            else:
                score = moe_score(r.moe, fz, group=user_id)
                s2 = None
        except Exception as e:  # keep the single-ranker score; never mutate the model
            logger.warning(f"MoE scoring failed in admin venue score: {e}")

    meta = r.venue_meta[vi]
    distance_m = None
    if origin is not None and meta["lat"] is not None and meta["lng"] is not None:
        distance_m = round(_haversine_m(origin[0], origin[1], meta["lat"], meta["lng"]))

    return {
        "in_model": user_id in r.user_index,
        "score": round(score, 5),
        "score_std": round(math.sqrt(s2), 4) if s2 is not None else None,
        "uncertain": bool(s2 is not None and math.sqrt(s2) > UNCERTAIN_LOGIT_STD),
        "reasons": _recsys_reasons(r, user_id, ui, vi, f),
        "distance_from_centroid_m": distance_m,
    }


# ------------------------------------------------------------ visit propensity


def venue_predicted_regulars(r: RecommendationModel, place_id: str,
                             t0, t1, exclude_user_ids=(),
                             limit: int = MAX_PREDICTED_REGULARS) -> dict:
    """Habitual-visitor forecast for one venue over [t0, t1): the ranked
    [(user_id, p)] from services.em.visit_propensity.expected_visitors,
    minus exclude_user_ids (callers pass the bounce-forecast people so the
    two lists never overlap).

    Returns {"active", "reason", "items"}: items are
    {"user_id", "p_visit", "source": "visit_propensity"} ranked by p_visit
    descending. When the propensity model was not fitted, active is False,
    items is empty and reason says why — nothing is fabricated. An empty
    list under an active model also carries a reason (labeled empty state),
    otherwise reason is None."""
    prop = getattr(r, "propensity", None)
    if prop is None:
        return {
            "active": False,
            "reason": ("visit-propensity model not fitted "
                       "(no timestamped check-in history)"),
            "items": [],
        }
    exclude = set(exclude_user_ids)
    ranked = expected_visitors(prop, place_id, t0, t1,
                               limit=limit + len(exclude))
    items = [
        {"user_id": u, "p_visit": float(p), "source": "visit_propensity"}
        for (u, p) in ranked if u not in exclude
    ][:limit]
    reason = None
    if not items:
        reason = ("no habitual visitors predicted: no user with check-in "
                  "history at this venue cleared the probability floor")
    return {"active": True, "reason": reason, "items": items}


def simulate_group(m: MatchingModel, r: Optional[RecommendationModel],
                   user_ids: list, place_id: Optional[str] = None,
                   now_ts: Optional[float] = None) -> dict:
    """Pairwise interaction matrices for a hypothetical group.

    The matching model has no venue conditioning, so the matrices are
    venue-INDEPENDENT; the optional venue block only adds each user's
    recsys affinity to that venue. `r` may be None when place_id is None."""
    now_ts = now_ts if now_ts is not None else time.time()
    ids = list(user_ids)
    n = len(ids)

    post = {}
    for a in ids:
        for b in ids:
            if a != b:
                post[(a, b)] = pair_posterior(m, a, b, now_ts)

    directed_p = [[None] * n for _ in range(n)]
    mutual_p = [[None] * n for _ in range(n)]
    already_follows = [[False] * n for _ in range(n)]
    uncertain = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            fwd = post[(ids[i], ids[j])]
            rev = post[(ids[j], ids[i])]
            directed_p[i][j] = round(fwd["p"], 4)
            mutual_p[i][j] = round(fwd["p"] * rev["p"], 4)
            already_follows[i][j] = ids[j] in m.following.get(ids[i], set())
            uncertain[i][j] = fwd["sd"] > UNCERTAIN_SD

    pairs = []
    expected_new_mutual = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            fwd = post[(ids[i], ids[j])]
            rev = post[(ids[j], ids[i])]
            p_mutual = fwd["p"] * rev["p"]
            already_mutual = already_follows[i][j] and already_follows[j][i]
            if not already_mutual:
                expected_new_mutual += p_mutual
            pairs.append({
                "i": i,
                "j": j,
                "p_i_to_j": round(fwd["p"], 4),
                "p_j_to_i": round(rev["p"], 4),
                "p_mutual": round(p_mutual, 4),
                "mu_i_to_j": fwd["mu"],
                "sd_i_to_j": fwd["sd"],
                "mu_j_to_i": rev["mu"],
                "sd_j_to_i": rev["sd"],
                "already_mutual": already_mutual,
                "reasons": _matching_reasons(m, ids[i], ids[j], fwd, rev),
            })
    pairs.sort(key=lambda pr: (-pr["p_mutual"], pr["i"], pr["j"]))

    expected_new_follows = sum(
        post[(ids[i], ids[j])]["p"]
        for i in range(n) for j in range(n)
        if i != j and not already_follows[i][j]
    )

    venue = None
    if place_id is not None:
        in_recsys = bool(r is not None and place_id in r.venue_index)
        per_user = []
        for uid in ids:
            scored = score_user_venue(r, uid, place_id) if in_recsys else None
            if scored is None:
                per_user.append({
                    "user_id": uid,
                    "in_model": bool(r is not None and uid in r.user_index),
                    "score": None,
                    "score_std": None,
                    "uncertain": None,
                    "reasons": [],
                    "distance_from_centroid_m": None,
                })
            else:
                per_user.append({"user_id": uid, **scored})
        venue = {"place_id": place_id, "in_recsys_model": in_recsys,
                 "per_user": per_user}

    return {
        "matrix": {
            "directed_p": directed_p,
            "mutual_p": mutual_p,
            "already_follows": already_follows,
            "uncertain": uncertain,
        },
        "pairs": pairs,
        "expected_new_follows": round(expected_new_follows, 3),
        "expected_new_mutual_matches": round(expected_new_mutual, 3),
        "existing_edges": sum(row.count(True) for row in already_follows),
        "venue": venue,
    }
