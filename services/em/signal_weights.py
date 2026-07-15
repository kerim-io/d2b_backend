"""Semi-supervised Dawid–Skene-style EM for interaction signal weights.

Learns per-signal-type weights for the recommendation interaction matrix —
the data-driven replacement for the hand-set W_CHECKIN / W_BOUNCE_ATTENDED /
W_FEED_POST / W_FEED_VIEW / W_PLACE_VIEW constants in
services.recommendations. numpy only.

Model: every distinct (user, place) pair carries a latent label
L ~ Bernoulli(pi) — "the user genuinely likes this venue". Each signal
type s fires on a pair with probability alpha_s = P(s present | L=1) and
beta_s = P(s present | L=0); presence is binarized per pair, with
naive-Bayes independence across signal types. Pairs exhibiting any STRONG
signal (check-in, attended bounce) are clamped to L=1 — the
semi-supervised anchor that pins the meaning of L and kills
label-switching. EM alternates:

  E-step  q = P(L=1 | weak-signal presence AND absence) for unanchored
          pairs, from the naive-Bayes log-likelihood ratio;
  M-step  pi, alpha_s, beta_s from posterior-weighted counts with
          Laplace (+1/+2) smoothing, probabilities clipped.

A signal's evidential value is its log-likelihood ratio
raw_s = log(alpha_s / beta_s), floored at RAW_LOG_ODDS_FLOOR. Weights are
raw_s rescaled so 'checkin' lands exactly on defaults['checkin'], then
clipped to [WEIGHT_MIN, WEIGHT_MAX]. Strong signals keep their default
weights — they are the supervision, not the target — and any weak signal
present on fewer than MIN_SIGNAL_PAIR_OCCURRENCES pairs keeps its default.
Every degenerate case (too few pairs, no anchors, non-finite numerics)
returns the defaults unchanged rather than raising.

Diagnostics: pass return_diagnostics=True to get (weights, diagnostics);
the same dict also replaces the contents of module-level
`last_diagnostics` (mutated in place, so imported references stay live).
Keys: 'loglik_path' (observed-data log-likelihood per EM iteration),
'objective_path' (loglik + Beta(2,2) log-prior — the MAP objective EM
maximizes, guaranteed non-decreasing), 'pi', 'alpha', 'beta',
'raw_log_odds', 'n_pairs', 'n_anchored', 'iterations', and 'fallback'
(None, or the reason defaults were returned).
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

# --- Probability / weight guards ---
PROB_CLIP = 1e-4                    # alpha, beta, pi clipped to [clip, 1-clip]
RAW_LOG_ODDS_FLOOR = 0.01
WEIGHT_MIN = 0.05
# Weak signals must stay below the recommender's `heavy history` exclusion
# threshold (0.5 in recommend_for_user): a venue someone merely viewed must
# never be reclassified as visited and dropped from their suggestions.
WEIGHT_MAX = 0.45
MIN_SIGNAL_PAIR_OCCURRENCES = 10    # thinner weak signals keep their default
ANCHOR_SIGNAL = "checkin"           # learned scale is calibrated to this one

# EM initialization / stopping
INIT_ALPHA = 0.6
INIT_BETA = 0.2
INIT_JITTER = 0.05
CONVERGENCE_RTOL = 1e-9

last_diagnostics: dict = {}


def learn_signal_weights(
    observations,
    defaults: dict,
    strong: frozenset = frozenset({"checkin", "bounce_attended"}),
    min_pairs: int = 200,
    iters: int = 50,
    seed: int = 7,
    return_diagnostics: bool = False,
) -> dict:
    """Learn signal-type weights from (user_id, place_id, signal_type) tuples.

    `defaults` defines the full signal vocabulary (unknown types in
    `observations` are ignored) and the fallback values. Returns
    {signal_type: weight}, or (weights, diagnostics) when
    return_diagnostics=True.
    """
    signals = sorted(defaults)
    sig_index = {s: i for i, s in enumerate(signals)}
    weak = [s for s in signals if s not in strong]

    pairs: dict[tuple, set] = {}
    for obs in observations:
        try:
            uid, pid, stype = obs
        except (TypeError, ValueError):
            continue
        si = sig_index.get(stype)
        if si is not None:
            pairs.setdefault((uid, pid), set()).add(si)

    diag = {
        "n_pairs": len(pairs), "n_anchored": 0, "iterations": 0,
        "loglik_path": [], "objective_path": [],
        "pi": None, "alpha": {}, "beta": {}, "raw_log_odds": {},
        "fallback": None,
    }

    def _finish(weights: dict, reason=None):
        diag["fallback"] = reason
        last_diagnostics.clear()
        last_diagnostics.update(diag)
        if reason:
            logger.info("signal-weight EM fallback: %s", reason)
        result = dict(weights)
        return (result, diag) if return_diagnostics else result

    if len(pairs) < min_pairs:
        return _finish(defaults, f"{len(pairs)} distinct pairs < min_pairs={min_pairs}")
    if not weak:
        return _finish(defaults, "no weak signal types to learn")
    if ANCHOR_SIGNAL not in defaults:
        return _finish(defaults, f"'{ANCHOR_SIGNAL}' missing from defaults")

    n, k = len(pairs), len(signals)
    X = np.zeros((n, k))
    for row, present in enumerate(pairs.values()):
        X[row, list(present)] = 1.0

    strong_idx = [sig_index[s] for s in signals if s in strong]
    weak_idx = [sig_index[s] for s in weak]
    anchored = X[:, strong_idx].any(axis=1) if strong_idx else np.zeros(n, dtype=bool)
    diag["n_anchored"] = int(anchored.sum())
    if diag["n_anchored"] == 0:
        return _finish(defaults, "no anchored pairs — no supervision for L")

    occurrences = X.sum(axis=0)
    if occurrences[sig_index[ANCHOR_SIGNAL]] < MIN_SIGNAL_PAIR_OCCURRENCES:
        return _finish(defaults, f"anchor '{ANCHOR_SIGNAL}' too thin to calibrate")

    Xw = X[:, weak_idx]
    rng = np.random.default_rng(seed)
    lo, hi = PROB_CLIP, 1.0 - PROB_CLIP
    alpha = np.clip(INIT_ALPHA + INIT_JITTER * rng.standard_normal(len(weak)), lo, hi)
    beta = np.clip(INIT_BETA + INIT_JITTER * rng.standard_normal(len(weak)), lo, hi)
    pi = 0.5
    q = np.where(anchored, 1.0, 0.5)

    prev_obj = -np.inf
    for it in range(iters):
        # E-step (weak signals only; strong ones are the clamp, not evidence)
        log1 = Xw @ np.log(alpha) + (1.0 - Xw) @ np.log1p(-alpha) + np.log(pi)
        log0 = Xw @ np.log(beta) + (1.0 - Xw) @ np.log1p(-beta) + np.log1p(-pi)
        hi_ll = np.maximum(log1, log0)
        lse = hi_ll + np.log(np.exp(log1 - hi_ll) + np.exp(log0 - hi_ll))
        q = np.where(anchored, 1.0,
                     1.0 / (1.0 + np.exp(np.clip(log0 - log1, -700.0, 700.0))))

        loglik = float(np.where(anchored, log1, lse).sum())
        log_prior = float(np.sum(np.log(alpha) + np.log1p(-alpha)
                                 + np.log(beta) + np.log1p(-beta)))
        obj = loglik + log_prior
        if not np.isfinite(obj):
            return _finish(defaults, "non-finite EM objective")
        diag["loglik_path"].append(loglik)
        diag["objective_path"].append(obj)
        diag["iterations"] = it + 1

        # M-step
        s1 = float(q.sum())
        s0 = float(n) - s1
        pi = float(np.clip(s1 / n, lo, hi))
        alpha = np.clip((q @ Xw + 1.0) / (s1 + 2.0), lo, hi)
        beta = np.clip(((1.0 - q) @ Xw + 1.0) / (s0 + 2.0), lo, hi)

        if abs(obj - prev_obj) < CONVERGENCE_RTOL * max(1.0, abs(obj)):
            break
        prev_obj = obj

    # Final full-vocabulary rates from the converged posterior (strong-signal
    # rates are needed only to place the anchor on the log-odds scale)
    s1 = float(q.sum())
    s0 = float(n) - s1
    alpha_full = np.clip((q @ X + 1.0) / (s1 + 2.0), lo, hi)
    beta_full = np.clip(((1.0 - q) @ X + 1.0) / (s0 + 2.0), lo, hi)
    raw = np.maximum(np.log(alpha_full / beta_full), RAW_LOG_ODDS_FLOOR)
    if not (np.isfinite(alpha_full).all() and np.isfinite(beta_full).all()
            and np.isfinite(raw).all()):
        return _finish(defaults, "non-finite learned parameters")

    diag["pi"] = pi
    diag["alpha"] = {s: float(alpha_full[sig_index[s]]) for s in signals}
    diag["beta"] = {s: float(beta_full[sig_index[s]]) for s in signals}
    diag["raw_log_odds"] = {s: float(raw[sig_index[s]]) for s in signals}

    scale = defaults[ANCHOR_SIGNAL] / raw[sig_index[ANCHOR_SIGNAL]]
    if not np.isfinite(scale) or scale <= 0:
        return _finish(defaults, "degenerate calibration scale")

    weights = {}
    for s in signals:
        if s in strong or occurrences[sig_index[s]] < MIN_SIGNAL_PAIR_OCCURRENCES:
            weights[s] = defaults[s]
        else:
            weights[s] = float(np.clip(raw[sig_index[s]] * scale,
                                       WEIGHT_MIN, WEIGHT_MAX))

    logger.info(
        "signal-weight EM: %d pairs (%d anchored), %d iters, pi=%.3f, weights=%s",
        n, diag["n_anchored"], diag["iterations"], pi,
        {s: round(w, 3) for s, w in weights.items()},
    )
    return _finish(weights)
