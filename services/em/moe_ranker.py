"""Mixture-of-experts pointwise logistic ranker, fit by EM.

Model: every group g (a user) carries one latent segment z_g drawn from
Categorical(pi) over K experts. Conditional on z_g = k, each labelled row i
belonging to that group is an independent Bernoulli under expert k:

    y_i | z_g = k  ~  Bernoulli(sigmoid(w_k . f_i + b_k))

Observed-data log-likelihood (what loglik_path tracks):

    L = sum_g logsumexp_k [ log pi_k + sum_{i in g} log p(y_i | z_g = k) ]

EM, generalized: the M-step is warm-started gradient descent on each
expert's weighted logistic loss (the weighted variant of
services.recommendations._fit_logistic — responsibilities multiply per-row
gradient contributions and the effective n), and an update is kept only if
it did not lower that expert's share of the Q function, so L is
non-decreasing across iterations.

    E-step   log r_gk = log pi_k + sum_{i in g} log p(y_i | k),
             normalized per group with logsumexp.
    M-step   expert k <- weighted logistic regression over ALL rows with
             per-row weight r_{g(i),k}; pi <- mean responsibility over
             groups, floored at PI_FLOOR and renormalized.

Scoring mixes the K expert sigmoids by the group's learned responsibilities
when the group was seen in training, by pi otherwise. numpy only.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

PI_FLOOR = 1e-3         # minimum mixture mass per expert
LOGIT_CLIP = 30.0


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis=axis) + np.log(np.exp(a - m).sum(axis=axis))


def _row_loglik(F: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, K) Bernoulli log-likelihood of every row under every expert."""
    Z = np.clip(F @ W.T + b[None, :], -LOGIT_CLIP, LOGIT_CLIP)
    return -np.where(y[:, None] > 0.5, np.logaddexp(0.0, -Z), np.logaddexp(0.0, Z))


def _weighted_loglik(F: np.ndarray, y: np.ndarray, sw: np.ndarray,
                     w: np.ndarray, b: float) -> float:
    z = np.clip(F @ w + b, -LOGIT_CLIP, LOGIT_CLIP)
    ll = -np.where(y > 0.5, np.logaddexp(0.0, -z), np.logaddexp(0.0, z))
    return float(sw @ ll)


def _fit_logistic_weighted(F: np.ndarray, y: np.ndarray, sw: np.ndarray,
                           w0: np.ndarray, b0: float,
                           epochs: int, lr: float, l2: float):
    """Weighted variant of services.recommendations._fit_logistic."""
    w = w0.copy()
    b = b0
    n_eff = max(float(sw.sum()), 1e-9)
    for _ in range(epochs):
        z = F @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -LOGIT_CLIP, LOGIT_CLIP)))
        g = sw * (p - y)
        w -= lr * (F.T @ g / n_eff + l2 * w)
        b -= lr * g.sum() / n_eff
    return w, b


def fit_moe_logistic(F, y, groups, K: int = 3, min_positives: int = 500,
                     epochs: int = 200, lr: float = 0.1, l2: float = 1e-3,
                     em_iters: int = 15, seed: int = 13) -> Optional[dict]:
    """Fit the K-expert mixture by EM. Returns None on thin data."""
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] == 0 or F.shape[0] != y.shape[0]:
        return None
    K = max(1, int(K))
    em_iters = max(1, int(em_iters))

    g_index: dict = {}
    for g in groups:
        if g not in g_index:
            g_index[g] = len(g_index)
    n_groups = len(g_index)
    if float(y.sum()) < min_positives or n_groups < 2 * K:
        return None
    g_of_row = np.array([g_index[g] for g in groups], dtype=np.int64)

    n, d = F.shape
    rng = np.random.default_rng(seed)
    resp = rng.random((n_groups, K)) + 0.1
    resp /= resp.sum(axis=1, keepdims=True)

    W = np.zeros((K, d))
    b = np.zeros(K)
    pi = np.full(K, 1.0 / K)
    loglik_path: list[float] = []

    for _ in range(em_iters):
        # M-step
        for k in range(K):
            sw = resp[g_of_row, k]
            w_new, b_new = _fit_logistic_weighted(F, y, sw, W[k], b[k], epochs, lr, l2)
            # GEM guard: an update that lowered this expert's Q share would
            # break the monotone loglik guarantee — keep the warm start then.
            if _weighted_loglik(F, y, sw, w_new, b_new) >= _weighted_loglik(F, y, sw, W[k], b[k]):
                W[k], b[k] = w_new, b_new
        pi = np.maximum(resp.mean(axis=0), PI_FLOOR)
        pi = pi / pi.sum()

        # E-step + observed-data loglik under the new parameters
        group_ll = np.zeros((n_groups, K))
        np.add.at(group_ll, g_of_row, _row_loglik(F, y, W, b))
        log_post = np.log(pi)[None, :] + group_ll
        log_norm = _logsumexp(log_post, axis=1)
        resp = np.exp(log_post - log_norm[:, None])
        loglik_path.append(float(log_norm.sum()))

    logger.info(
        f"MoE ranker: K={K}, {n_groups} groups, {n} rows, "
        f"loglik {loglik_path[0]:.2f} -> {loglik_path[-1]:.2f}"
    )
    return {
        "experts_w": W,
        "experts_b": b,
        "pi": pi,
        "resp": {g: resp[j].copy() for g, j in g_index.items()},
        "loglik_path": loglik_path,
    }


def moe_score(model: dict, f_row, group=None) -> float:
    """Responsibility-weighted mixture of expert sigmoids for one feature row."""
    f = np.asarray(f_row, dtype=np.float64)
    z = np.clip(model["experts_w"] @ f + model["experts_b"], -LOGIT_CLIP, LOGIT_CLIP)
    p = 1.0 / (1.0 + np.exp(-z))
    mix = model["resp"].get(group) if group is not None else None
    if mix is None:
        mix = model["pi"]
    return float(mix @ p)
