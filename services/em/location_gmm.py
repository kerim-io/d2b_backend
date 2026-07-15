"""Weighted Gaussian-mixture location modes for a user's venue coordinates.

Model: a user's check-in coordinates are draws from a K-component mixture of
spherical 2-D Gaussians in a local tangent plane (meters), where each point
carries a positive weight w_i (recency-decayed mass). We maximize the
weighted log-likelihood

    L = sum_i w_i * log( sum_k pi_k * N(p_i | mu_k, sigma_k^2 I) )

by EM in which every E/M sum carries w_i. Variances are floored at
(250 m)^2 in the M-step because many check-ins share identical venue
coordinates; the floor is the constrained M-step maximizer, so EM stays
monotone. K = 1..min(max_k, distinct points) is selected by BIC with
effective sample size n_eff = sum(w):

    BIC = -2 * L + n_params * ln(n_eff),  n_params = (K-1) + 2K + K

Coordinates are projected to meters around the weighted mean before fitting
and component means are converted back to lat/lng on output. This replaces
the old single weighted-mean centroid: a commuter gets one mode per city,
and `primary_origin` is the highest-share mode. numpy only.
"""

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

SIGMA_FLOOR_M = 250.0
VAR_FLOOR_M2 = SIGMA_FLOOR_M ** 2
MAX_EM_ITERS = 100
LOGLIK_TOL = 1e-6
MIN_EFFECTIVE_MASS = 1e-9

M_PER_DEG_LAT = 110540.0
M_PER_DEG_LNG_EQUATOR = 111320.0

_TINY = 1e-12


def fit_location_modes(points, weights, max_k: int = 3, seed: int = 7) -> list[dict]:
    """Fit location modes to weighted (lat, lng) points.

    Returns mode dicts {'lat', 'lng', 'share', 'sigma_m'} sorted by share
    descending; shares sum to 1. Never raises on valid input.
    """
    n = len(points)
    if n == 0:
        return []

    pts = np.asarray(points, dtype=float).reshape(n, 2)
    w = np.clip(np.asarray(weights, dtype=float).reshape(n), 0.0, None)
    n_eff = float(w.sum())

    if n == 1 or n_eff < MIN_EFFECTIVE_MASS:
        if n_eff >= MIN_EFFECTIVE_MASS:
            lat0 = float(np.dot(w, pts[:, 0]) / n_eff)
            lng0 = float(np.dot(w, pts[:, 1]) / n_eff)
        else:
            lat0 = float(pts[:, 0].mean())
            lng0 = float(pts[:, 1].mean())
        return [{"lat": lat0, "lng": lng0, "share": 1.0, "sigma_m": SIGMA_FLOOR_M}]

    lat0 = float(np.dot(w, pts[:, 0]) / n_eff)
    lng0 = float(np.dot(w, pts[:, 1]) / n_eff)
    cos0 = max(abs(math.cos(math.radians(lat0))), 1e-6)
    xy = np.column_stack([
        (pts[:, 1] - lng0) * M_PER_DEG_LNG_EQUATOR * cos0,
        (pts[:, 0] - lat0) * M_PER_DEG_LAT,
    ])

    n_distinct = len(np.unique(pts, axis=0))
    k_max = max(1, min(int(max_k), n_distinct))

    best_fit = None
    best_bic = math.inf
    for k in range(1, k_max + 1):
        fit = _fit_gmm(xy, w, k, seed)
        n_params = (k - 1) + 2 * k + k
        # Floor: recency decay can push n_eff below 1, where ln(n_eff) < 0
        # turns the complexity penalty into a reward and always picks k_max.
        bic = -2.0 * fit["loglik"] + n_params * math.log(max(n_eff, 2.0))
        if bic < best_bic:
            best_bic = bic
            best_fit = fit

    shares = best_fit["shares"]
    shares = shares / max(float(shares.sum()), _TINY)
    modes = []
    for k in range(len(shares)):
        mx, my = best_fit["means_xy"][k]
        modes.append({
            "lat": lat0 + float(my) / M_PER_DEG_LAT,
            "lng": lng0 + float(mx) / (M_PER_DEG_LNG_EQUATOR * cos0),
            "share": float(shares[k]),
            "sigma_m": float(math.sqrt(best_fit["sigma2"][k])),
        })
    modes.sort(key=lambda m: m["share"], reverse=True)
    return modes


def primary_origin(modes) -> tuple[float, float] | None:
    """(lat, lng) of the highest-share mode, or None for empty modes."""
    if not modes:
        return None
    top = max(modes, key=lambda m: m["share"])
    return (top["lat"], top["lng"])


def _fit_gmm(xy: np.ndarray, w: np.ndarray, k: int, seed: int) -> dict:
    """Weighted EM for a k-component spherical GMM in the meter plane.

    Returns means_xy (k,2), sigma2 (k,), shares (k,), loglik, and the
    per-iteration weighted log-likelihood path (monotone non-decreasing).
    """
    n = xy.shape[0]
    n_eff = max(float(w.sum()), _TINY)
    rng = np.random.default_rng(seed)

    means = _kmeanspp_init(xy, w, k, rng)
    d2 = _sq_dists(xy, means)
    assign = d2.argmin(axis=1)
    shares = np.full(k, _TINY)
    sigma2 = np.full(k, VAR_FLOOR_M2)
    for j in range(k):
        mask = assign == j
        mass = float(w[mask].sum())
        if mass > _TINY:
            shares[j] = mass
            sigma2[j] = max(float(np.dot(w[mask], d2[mask, j]) / (2.0 * mass)), VAR_FLOOR_M2)
    shares = shares / shares.sum()

    loglik_path: list[float] = []
    prev_ll = -math.inf
    converged = False
    for _ in range(MAX_EM_ITERS):
        d2 = _sq_dists(xy, means)
        log_dens = -np.log(2.0 * math.pi * sigma2)[None, :] - d2 / (2.0 * sigma2)[None, :]
        log_joint = np.log(np.maximum(shares, _TINY))[None, :] + log_dens
        m = log_joint.max(axis=1, keepdims=True)
        log_norm = m[:, 0] + np.log(np.exp(log_joint - m).sum(axis=1))
        ll = float(np.dot(w, log_norm))
        loglik_path.append(ll)

        resp = np.exp(log_joint - log_norm[:, None])
        wr = resp * w[:, None]
        mass_k = wr.sum(axis=0)
        safe_mass = np.maximum(mass_k, _TINY)
        shares = mass_k / n_eff
        shares = np.maximum(shares, 0.0)
        shares = shares / max(float(shares.sum()), _TINY)
        means = (wr.T @ xy) / safe_mass[:, None]
        d2_new = _sq_dists(xy, means)
        sigma2 = np.maximum((wr * d2_new).sum(axis=0) / (2.0 * safe_mass), VAR_FLOOR_M2)

        if abs(ll - prev_ll) < LOGLIK_TOL:
            converged = True
            break
        prev_ll = ll

    return {
        "means_xy": means,
        "sigma2": sigma2,
        "shares": shares,
        "loglik": loglik_path[-1],
        "loglik_path": loglik_path,
        "n_iter": len(loglik_path),
        "converged": converged,
    }


def _kmeanspp_init(xy: np.ndarray, w: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = xy.shape[0]
    base = w / max(float(w.sum()), _TINY)
    centers = [xy[rng.choice(n, p=base)]]
    for _ in range(1, k):
        d2 = _sq_dists(xy, np.asarray(centers)).min(axis=1)
        scores = w * d2
        total = float(scores.sum())
        if total <= _TINY:
            centers.append(xy[rng.choice(n, p=base)])
        else:
            centers.append(xy[rng.choice(n, p=scores / total)])
    return np.asarray(centers, dtype=float)


def _sq_dists(xy: np.ndarray, means: np.ndarray) -> np.ndarray:
    diff = xy[:, None, :] - means[None, :, :]
    return (diff ** 2).sum(axis=2)
