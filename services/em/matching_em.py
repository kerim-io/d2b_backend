"""Empirical-Bayes EM calibration for the social matching model.

services/matching.py scores each directed pair (i -> j) with a fixed
generative model: a latent affinity

    A_ij ~ N(mu0_ij, prior_var)
    mu0_ij = b + w . (taste, graph, kappa, mag_z) + idea_boost * 1[idea pair]

observed by behavioral events, event e of type t contributing the Gaussian
power likelihood N(y_t | A_ij, sigma_t^2)^{d_e}, with d_e in (0, 1] the
pre-computed recency discount. That module's EVIDENCE table (y_t, sigma_t)
and prior weights (b, w) are hand-set; this module learns them from the
event log by EM, holding prior_var and idea_boost FIXED to anchor the
latent scale (the likelihood is otherwise invariant to affine rescaling).

E-step — the exact conjugate posterior per pair (the same algebra as
pair_posterior in services/matching.py):

    lam_ij = 1/prior_var + SUM_e d_e / sigma_{t(e)}^2
    m_ij   = (mu0_ij/prior_var + SUM_e d_e y_{t(e)} / sigma_{t(e)}^2) / lam_ij
    v_ij   = 1 / lam_ij

M-step — maximizes the expected complete-data log likelihood:

    y_t       = SUM_e d_e m_ij(e) / SUM_e d_e             (events of type t)
    sigma_t^2 = SUM_e d_e ((y_t - m_ij(e))^2 + v_ij(e)) / SUM_e d_e
    w         = OLS of (m_ij - idea offset - init_b) on features

The intercept is NOT fitted: init_b anchors zero-evidence pairs to the
empirical base rate, and the evidenced-pair population is too selected to
re-estimate it. Types whose total discounted weight SUM_e d_e falls below
min_events_per_type keep their init values; y_t moves within a trust region
of its init (± Y_TRUST, sign-preserving) and sigma_t is capped at SIGMA_MAX.

Degeneracy, and the guards it forces: the "observed" value of an event is
its own type's table entry, so the marginal likelihood is improper — its
supremum is the consensus collapse (all y_t equal, weights -> 0,
sigma_t -> 0), and EM approaches it monotonically after an informative
transient. The early iterations do the genuine empirical-Bayes work, moving
each y_t toward the affinity that the feature prior and co-occurring
evidence assign to pairs holding that event type; the feature prior is the
sole external anchor, so calibration is only as good as it. Two stopping
guards keep the fit in the useful regime: the loop halts at the first
M-step that would push an updated sigma_t to the SIGMA_MIN floor (the
collapse signature — the previous iterate is kept), and on relative
log-likelihood convergence. Callers wanting a conservative correction
should pass small iters and inspect loglik_path.

Diagnostics: loglik_path records, before the first iteration and after each
one, the exact marginal log likelihood — per pair the event-value vector is
jointly Gaussian with mean mu0 * ones and covariance
diag(sigma_t^2 / d_e) + prior_var * ones ones^T, evaluated with a
slogdet/solve on the small dense per-pair matrix. With uniform d_e = 1 the
EM guarantee makes this path monotone non-decreasing whenever no clip
binds; d_e < 1 introduces a power-likelihood normalizer the plain Gaussian
marginal does not see, so tiny dips are possible there.

evaluate_matching_timesplit is the before/after check: calibrate on
pre-split events only (a short EVAL_CAL_ITERS run — the informative
transient), score every pre-split-evidenced pair's probit match tail
P(A_ij > TAU) under init vs calibrated parameters, and compare against
"followed after the split" labels via rank-statistic AUC and precision@10.
"""

import logging
import math
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

TAU = 1.0                # affinity threshold defining a "match" — mirrors services.matching.TAU
Y_CLIP = 3.0
SIGMA_MIN = 0.15
SIGMA_MAX = 3.0
Y_TRUST = 0.75    # y_t may move at most this far from its hand-set init
Y_SIGN_MIN = 0.05  # ...and never cross zero: a sign flip inverts semantics
D_MIN = 1e-9
LL_RTOL = 1e-9           # relative loglik gain below which EM is converged
EVAL_CAL_ITERS = 2       # short-run calibration for the time-split eval
EVAL_MIN_CANDIDATES = 20
EVAL_MIN_POSITIVES = 5
EVAL_PRECISION_K = 10

_LOG_2PI = math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


# ---------------- calibration ----------------


def calibrate_matching(
    evidence: dict,
    pair_features: dict,
    init_table: dict,
    init_weights: tuple,
    init_b: float,
    idea_pairs: frozenset = frozenset(),
    idea_boost: float = 0.3,
    prior_var: float = 1.0,
    iters: int = 30,
    min_events_per_type: int = 8,
    min_total_pairs: int = 30,
) -> Optional[dict]:
    """Learn (evidence table, prior weights, intercept) by EM.

    evidence: {(i, j): [(event_type, d_e)]} with d_e the recency discount in
    (0, 1]; pair_features: {(i, j): (taste, graph, kappa, mag_z)}. Returns
    None when fewer than min_total_pairs evidenced pairs also carry features.
    """
    if not math.isfinite(prior_var) or prior_var <= 0:
        logger.warning(f"calibrate_matching: invalid prior_var={prior_var}, using 1.0")
        prior_var = 1.0

    types = sorted(init_table)
    t_index = {t: k for k, t in enumerate(types)}

    pairs: list = []
    feats: list = []
    offs: list = []
    ev_pair: list = []
    ev_type: list = []
    ev_d: list = []
    pp_t: list = []
    pp_d: list = []
    unknown_events = 0
    for pair, events in evidence.items():
        f = pair_features.get(pair)
        if f is None or len(f) != 4:
            continue
        fv = [float(x) for x in f]
        if not all(math.isfinite(x) for x in fv):
            continue
        kept_t: list = []
        kept_d: list = []
        for etype, d in events:
            ti = t_index.get(etype)
            if ti is None:
                unknown_events += 1
                continue
            d = float(d)
            if not math.isfinite(d) or d <= 0:
                continue
            kept_t.append(ti)
            kept_d.append(min(max(d, D_MIN), 1.0))
        if not kept_t:
            continue
        p = len(pairs)
        pairs.append(pair)
        feats.append(fv)
        offs.append(idea_boost if pair in idea_pairs else 0.0)
        ev_pair.extend([p] * len(kept_t))
        ev_type.extend(kept_t)
        ev_d.extend(kept_d)
        pp_t.append(np.asarray(kept_t, dtype=np.intp))
        pp_d.append(np.asarray(kept_d, dtype=np.float64))

    n_pairs = len(pairs)
    if n_pairs < min_total_pairs:
        logger.info(f"calibrate_matching: {n_pairs} usable pairs < {min_total_pairs}, skipping")
        return None
    if unknown_events:
        logger.warning(f"calibrate_matching: ignored {unknown_events} events of unknown type")

    F = np.asarray(feats, dtype=np.float64)
    off = np.asarray(offs, dtype=np.float64)
    ep = np.asarray(ev_pair, dtype=np.intp)
    et = np.asarray(ev_type, dtype=np.intp)
    ed = np.asarray(ev_d, dtype=np.float64)
    n_types = len(types)

    y = np.asarray([float(init_table[t][0]) for t in types], dtype=np.float64)
    y = np.where(np.isfinite(y), y, 0.0)
    sig = np.asarray([float(init_table[t][1]) for t in types], dtype=np.float64)
    bad_sig = ~np.isfinite(sig) | (sig < 1e-6)
    if bad_sig.any():
        logger.warning(f"calibrate_matching: reset {int(bad_sig.sum())} invalid init sigmas to 1.0")
        sig = np.where(bad_sig, 1.0, sig)
    w = np.asarray([float(x) for x in init_weights], dtype=np.float64)
    b = float(init_b)

    d_per_type = np.bincount(et, weights=ed, minlength=n_types)
    upd = np.nonzero(d_per_type >= float(min_events_per_type))[0]

    # Trust region per type: the consensus-collapse drift must not carry a
    # y_t across zero (exposure_no_action turning positive would make
    # repeatedly-ignored co-presence read as attraction) nor arbitrarily far
    # from the hand-set table it is meant to refine.
    y_lo = np.maximum(y - Y_TRUST, np.where(y > 0, Y_SIGN_MIN, -Y_CLIP))
    y_hi = np.minimum(y + Y_TRUST, np.where(y < 0, -Y_SIGN_MIN, Y_CLIP))

    def loglik(y_: np.ndarray, sig_: np.ndarray, b_: float, w_: np.ndarray) -> float:
        mu0 = b_ + F @ w_ + off
        var = sig_ * sig_
        total = 0.0
        for p in range(n_pairs):
            ts_, ds_ = pp_t[p], pp_d[p]
            r = y_[ts_] - mu0[p]
            C = np.diag(var[ts_] / ds_) + prior_var
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0 or not np.isfinite(logdet):
                C = C + 1e-9 * np.eye(ts_.size)
                sign, logdet = np.linalg.slogdet(C)
                if sign <= 0 or not np.isfinite(logdet):
                    continue
            total += -0.5 * (ts_.size * _LOG_2PI + logdet + float(r @ np.linalg.solve(C, r)))
        return total

    loglik_path = [loglik(y, sig, b, w)]
    for _ in range(max(int(iters), 0)):
        # E-step
        var = sig * sig
        prec = ed / var[et]
        lam = 1.0 / prior_var + np.bincount(ep, weights=prec, minlength=n_pairs)
        mu0 = b + F @ w + off
        num = mu0 / prior_var + np.bincount(ep, weights=prec * y[et], minlength=n_pairs)
        m = num / lam
        v = 1.0 / lam

        # M-step: evidence table (well-supported types only)
        y_new = y.copy()
        wm = np.bincount(et, weights=ed * m[ep], minlength=n_types)
        y_new[upd] = np.clip(wm[upd] / d_per_type[upd], y_lo[upd], y_hi[upd])
        resid = y_new[et] - m[ep]
        ws = np.bincount(et, weights=ed * (resid * resid + v[ep]), minlength=n_types)
        sig_new = sig.copy()
        sig_new[upd] = np.sqrt(np.maximum(ws[upd] / d_per_type[upd], 0.0))
        if (sig_new[upd] < SIGMA_MIN).any():
            logger.warning(
                f"calibrate_matching: sigma under the {SIGMA_MIN} floor — likelihood "
                f"collapse, stopping after {len(loglik_path) - 1} iterations"
            )
            break
        sig_new[upd] = np.minimum(sig_new[upd], SIGMA_MAX)
        if np.all(np.isfinite(y_new)) and np.all(np.isfinite(sig_new)):
            y, sig = y_new, sig_new

        # M-step: prior weights only. The intercept stays pinned to init_b:
        # it was calibrated so a zero-evidence pair's match probability equals
        # the empirical base rate, and refitting it on evidenced pairs (a
        # selected, follow-heavy population) drags every stranger's prior up.
        beta, _, _, _ = np.linalg.lstsq(F, m - off - b, rcond=None)
        if np.all(np.isfinite(beta)):
            w = beta.copy()

        loglik_path.append(loglik(y, sig, b, w))
        if loglik_path[-1] - loglik_path[-2] < LL_RTOL * (1.0 + abs(loglik_path[-2])):
            break

    logger.info(
        f"calibrate_matching: {n_pairs} pairs, {ed.size} events, "
        f"loglik {loglik_path[0]:.2f} -> {loglik_path[-1]:.2f}"
    )
    return {
        "evidence_table": {t: (float(y[k]), float(sig[k])) for k, t in enumerate(types)},
        "weights": tuple(float(x) for x in w),
        "b": float(b),
        "loglik_path": [float(x) for x in loglik_path],
        "n_pairs": n_pairs,
    }


# ---------------- time-split evaluation ----------------


def _posterior_tail(events: list, features: tuple, table: dict, weights: tuple,
                    b: float, prior_var: float = 1.0) -> float:
    """P(A > TAU) under the conjugate posterior — pair_posterior's algebra."""
    mu0 = b + sum(wk * float(fk) for wk, fk in zip(weights, features))
    lam = 1.0 / prior_var
    num = mu0 / prior_var
    for etype, d in events:
        y_t, s_t = table[etype]
        s2 = max(float(s_t), 1e-6) ** 2
        lam += d / s2
        num += d * float(y_t) / s2
    return 1.0 - _phi((TAU - num / lam) * math.sqrt(lam))


def _rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC from average ranks (ties averaged)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n_pos = labels.sum()
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks_sorted = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        ranks_sorted[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = ranks_sorted
    return float((ranks[labels > 0].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _precision_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    k = min(k, len(scores))
    top = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")[:k]
    return float(np.asarray(labels, dtype=np.float64)[top].sum() / k)


def evaluate_matching_timesplit(
    events_by_pair: dict,
    pair_features: dict,
    follows_with_ts: dict,
    split_ts: float,
    init_table: dict,
    init_weights: tuple,
    init_b: float,
    decay_fn: Callable[[float], float],
) -> Optional[dict]:
    """Fit calibration on pre-split evidence, score candidates against
    post-split follows. events_by_pair: {(i, j): [(event_type, epoch_ts)]};
    follows_with_ts: {(i, j): follow_ts}; decay_fn maps age-in-seconds at the
    split to the discount d_e. Returns None below EVAL_MIN_POSITIVES
    positives or EVAL_MIN_CANDIDATES candidates."""
    pre: dict = {}
    for pair, events in events_by_pair.items():
        kept: list = []
        for etype, ts in events:
            if etype not in init_table or ts > split_ts:
                continue
            try:
                d = float(decay_fn(split_ts - ts))
            except Exception:
                continue
            if not math.isfinite(d) or d <= 0:
                continue
            kept.append((etype, min(d, 1.0)))
        if kept:
            pre[pair] = kept

    candidates = sorted(pre)
    if len(candidates) < EVAL_MIN_CANDIDATES:
        return None
    labels = np.asarray([
        1.0 if follows_with_ts.get(p, -math.inf) > split_ts else 0.0
        for p in candidates
    ])
    n_pos = int(labels.sum())
    if n_pos < EVAL_MIN_POSITIVES:
        return None

    fit = calibrate_matching(pre, pair_features, init_table, init_weights, init_b,
                             iters=EVAL_CAL_ITERS)
    if fit is None:
        logger.warning("evaluate_matching_timesplit: calibration skipped, comparing init to itself")
        cal_table, cal_w, cal_b = init_table, init_weights, init_b
    else:
        cal_table, cal_w, cal_b = fit["evidence_table"], fit["weights"], fit["b"]

    def score(table: dict, weights: tuple, intercept: float) -> np.ndarray:
        out = np.empty(len(candidates), dtype=np.float64)
        for k, pair in enumerate(candidates):
            f = pair_features.get(pair)
            if f is None or len(f) != 4:
                f = (0.0, 0.0, 0.0, 0.0)
            out[k] = _posterior_tail(pre[pair], f, table, weights, intercept)
        return out

    s_base = score(init_table, init_weights, init_b)
    s_cal = score(cal_table, cal_w, cal_b)

    return {
        "auc_baseline": _rank_auc(s_base, labels),
        "auc_calibrated": _rank_auc(s_cal, labels),
        "precision_at_10_baseline": _precision_at_k(s_base, labels, EVAL_PRECISION_K),
        "precision_at_10_calibrated": _precision_at_k(s_cal, labels, EVAL_PRECISION_K),
        "n_candidates": len(candidates),
        "n_positives": n_pos,
    }
