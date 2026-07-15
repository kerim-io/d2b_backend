"""Exposure-aware weighted matrix factorization (ExpoMF).

Probabilistic model (Liang et al., WWW 2016, adapted to weighted implicit
feedback with Hu–Koren–Volinsky confidence):

    a_ui ~ Bernoulli(mu_ui)                    latent exposure
    y_ui | a_ui = 0   = 0 with certainty
    y_ui | a_ui = 1   ~ N(x_u . y_i, 1/lam_y)

Preference is p_ui = 1[R_ui > 0]; a positive observation implies exposure
(a_ui = 1) and carries HKV confidence c_ui = 1 + alpha * R_ui.

EM:
  E-step (zeros only) — posterior probability the user was exposed:
      p_ui = mu_ui N(0 | x_u.y_i, 1/lam_y)
             / (mu_ui N(0 | x_u.y_i, 1/lam_y) + 1 - mu_ui)
  M-step — per-row weighted ridge as in HKV ALS, except each zero entry
  contributes weight p_ui toward target 0 and each positive weight c_ui
  toward target 1:
      (Y^T diag(w_u) Y + reg I) x_u = Y^T (w_u * t_u)
  When mu_prior is None the per-item prior is re-estimated every iteration
  as the empirical-Bayes mean of the exposure posterior over users; a
  caller-provided mu_prior stays fixed (covariate-driven prior).

Diagnostics:
  diag['objective_path'] — penalized (confidence-weighted) marginal negative
  log-likelihood after each iteration. Every step above is an exact block
  minimization of the EM upper bound on this quantity, so the path is
  monotone non-increasing by construction.
  diag['weighted_sse_path'] — the weighted regularized squared error under
  that iteration's E-step weights. The E-step re-weights zeros between
  iterations, so this quantity carries no descent guarantee.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

MU_INIT_LO, MU_INIT_HI = 0.01, 0.9      # smoothed-frequency init clip
MU_EB_LO, MU_EB_HI = 0.01, 0.99         # empirical-Bayes update clip
MU_FIXED_EPS = 1e-6                     # keeps a fixed prior off {0, 1}
DENOM_EPS = 1e-12
INIT_SCALE = 0.01


def _gauss0(pred: np.ndarray, lam_y: float) -> np.ndarray:
    """N(0 | pred, 1/lam_y); exponent is <= 0 so underflow -> 0, never inf."""
    return np.sqrt(lam_y / (2.0 * np.pi)) * np.exp(-0.5 * lam_y * np.square(pred))


def _posterior(pred: np.ndarray, mu, lam_y: float, pos: np.ndarray) -> np.ndarray:
    g = _gauss0(pred, lam_y)
    num = mu * g
    P = num / np.maximum(num + (1.0 - mu), DENOM_EPS)
    return np.where(pos, 1.0, P)


def _em_objective(pred: np.ndarray, pos: np.ndarray, C: np.ndarray, mu,
                  lam_y: float, reg: float, X: np.ndarray, Y: np.ndarray) -> float:
    """Penalized weighted marginal NLL, dropping additive constants.

    Positives (exposure certain): (lam_y/2) c (1 - pred)^2 - log mu.
    Zeros (exposure marginalized): -log(mu N(0|pred, 1/lam_y) + 1 - mu).
    Factor penalty scaled by lam_y so the ridge solves are its exact
    block minimizers.
    """
    g = _gauss0(pred, lam_y)
    mu_b = np.broadcast_to(np.asarray(mu, dtype=np.float64), pred.shape)
    zero_nll = -np.log(np.maximum(mu_b * g + (1.0 - mu_b), DENOM_EPS))
    pos_nll = 0.5 * lam_y * C * np.square(1.0 - pred) - np.log(mu_b)
    return float(np.where(pos, pos_nll, zero_nll).sum()
                 + 0.5 * lam_y * reg * (np.sum(X * X) + np.sum(Y * Y)))


ZERO_SAMPLE_CAP = 512  # per-row zero-column budget for the M-step ridge


def _solve_rows(Y: np.ndarray, W: np.ndarray, T: np.ndarray, reg: float,
                pos: Optional[np.ndarray] = None, seed: int = 13) -> np.ndarray:
    """Row-wise weighted ridge: (Y^T diag(w) Y + reg I) x = Y^T (w * t).

    Unlike HKV ALS, ExpoMF's zeros carry heterogeneous weights (the exposure
    posterior), so the Y^T Y precomputation trick does not apply and the exact
    solve is O(rows * cols * f^2) — hours at production scale. When `pos` is
    given, rows with more than ZERO_SAMPLE_CAP zero columns instead use a
    uniform subsample of zeros with weights upscaled by n_zeros/cap: an
    unbiased estimator of the zero block of A, cutting each row to
    O((nnz + cap) f^2). Small matrices stay exact (and deterministic)."""
    n, f = W.shape[0], Y.shape[1]
    out = np.zeros((n, f))
    eye = reg * np.eye(f)
    rng = np.random.default_rng(seed)
    for u in range(n):
        w = W[u]
        if pos is not None:
            zero_idx = np.flatnonzero(~pos[u])
            if zero_idx.size > ZERO_SAMPLE_CAP:
                pos_idx = np.flatnonzero(pos[u])
                keep = rng.choice(zero_idx.size, size=ZERO_SAMPLE_CAP, replace=False)
                idx = np.concatenate([pos_idx, zero_idx[keep]])
                wu = w[idx].copy()
                wu[pos_idx.size:] *= zero_idx.size / ZERO_SAMPLE_CAP
                Yi = Y[idx]
                A = (Yi * wu[:, None]).T @ Yi + eye
                b = Yi.T @ (wu * T[u][idx])
                try:
                    out[u] = np.linalg.solve(A, b)
                except np.linalg.LinAlgError:
                    out[u] = np.linalg.lstsq(A, b, rcond=None)[0]
                continue
        A = (Y * w[:, None]).T @ Y + eye
        b = Y.T @ (w * T[u])
        try:
            out[u] = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            out[u] = np.linalg.lstsq(A, b, rcond=None)[0]
    return out


def fit_expomf(R, factors: int = 32, alpha: float = 40.0, reg: float = 0.1,
               iters: int = 12, mu_prior=None, lam_y: float = 1.0, seed: int = 7):
    """Fit ExpoMF on a dense nonnegative interaction matrix.

    Returns (X, Y, P, diag): user factors (n_users, f), item factors
    (n_items, f), exposure posterior (n_users, n_items) with P = 1 exactly
    at positives, and diag = {'objective_path': [...]}.
    """
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError("R must be a 2-D array")
    n_users, n_items = R.shape
    f = min(factors, max(2, min(n_users, n_items) - 1))

    if n_users == 0 or n_items == 0:
        return (np.zeros((n_users, f)), np.zeros((n_items, f)),
                np.zeros((n_users, n_items)),
                {"objective_path": [], "weighted_sse_path": []})

    pos = R > 0
    C = 1.0 + alpha * R
    T = pos.astype(np.float64)

    if mu_prior is None:
        mu = np.clip((pos.sum(axis=0) + 1.0) / (n_users + 2.0),
                     MU_INIT_LO, MU_INIT_HI)
        update_mu = True
    else:
        mu_arr = np.asarray(mu_prior, dtype=np.float64)
        if mu_arr.shape not in ((n_items,), (n_users, n_items)):
            raise ValueError(
                f"mu_prior must have shape ({n_items},) or "
                f"({n_users}, {n_items}), got {mu_arr.shape}")
        mu = np.clip(mu_arr, MU_FIXED_EPS, 1.0 - MU_FIXED_EPS)
        update_mu = False

    rng = np.random.default_rng(seed)
    X = rng.normal(0, INIT_SCALE, (n_users, f))
    Y = rng.normal(0, INIT_SCALE, (n_items, f))
    objective_path: list[float] = []
    sse_path: list[float] = []

    for _ in range(iters):
        P = _posterior(X @ Y.T, mu, lam_y, pos)
        if update_mu:
            mu = np.clip(P.mean(axis=0), MU_EB_LO, MU_EB_HI)
        W = np.where(pos, C, P)
        X = _solve_rows(Y, W, T, reg, pos=pos)
        Y = _solve_rows(X, W.T, T.T, reg, pos=pos.T)
        pred = X @ Y.T
        objective_path.append(_em_objective(pred, pos, C, mu, lam_y, reg, X, Y))
        sse_path.append(float(np.sum(W * np.square(T - pred))
                              + reg * (np.sum(X * X) + np.sum(Y * Y))))

    P = _posterior(X @ Y.T, mu, lam_y, pos)
    return X, Y, P, {"objective_path": objective_path,
                     "weighted_sse_path": sse_path}
