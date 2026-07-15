"""Laplace approximation for the logistic ranker.

The ranker is MAP logistic regression (services.recommendations._fit_logistic:
gradient descent on mean cross-entropy + (l2/2)||w||^2, bias unregularized).
Around the MAP weights the posterior is approximated as

    p(w | D) ~= N(w_MAP, A^-1),   A = Phi^T diag(z) Phi + diag(alpha)

with Phi the bias-augmented design matrix, z_i = p_i (1 - p_i) evaluated at
w_MAP (optionally scaled by per-row sample weights — the mixture-of-experts
case passes responsibilities), and alpha the prior precision. Because the fit
minimizes the MEAN cross-entropy, the equivalent summed objective has
alpha = n * l2 on the weight coordinates; the bias gets an effectively flat
prior. A candidate row f then carries predictive logit variance
s^2 = f~^T A^-1 f~ and is scored with MacKay's moderated sigmoid
sigma(kappa(s^2) * m), kappa = 1/sqrt(1 + pi * s^2 / 8), which shrinks
uncertain scores toward 0.5 instead of serving confident guesses.
"""

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

BIAS_PRIOR_PRECISION = 1e-6
_JITTERS = (0.0, 1e-9, 1e-6, 1e-3)


def logistic_laplace_cov(Fz, y, w, b, l2=1e-3, sample_weight=None):
    """Posterior covariance N(w_MAP, A^-1) of the bias-augmented weights.

    Fz: (n, d) standardized features the ranker was fit on; y: (n,) labels
    (only used for shape checks — the Hessian depends on Fz and w_MAP alone);
    w, b: the MAP fit. Returns a (d+1, d+1) covariance with the bias as the
    last coordinate, or None when the Hessian cannot be stably inverted.
    """
    Fz = np.asarray(Fz, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if Fz.ndim != 2 or Fz.shape[0] == 0 or Fz.shape[1] != w.shape[0]:
        return None
    n, d = Fz.shape

    phi = np.hstack([Fz, np.ones((n, 1))])
    logits = np.clip(phi @ np.append(w, b), -30, 30)
    p = 1.0 / (1.0 + np.exp(-logits))
    z = p * (1.0 - p)
    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=np.float64)
        if sw.shape[0] != n:
            return None
        z = z * np.maximum(sw, 0.0)

    # Mean-CE fit => summed-objective prior precision is n * l2 per weight.
    alpha = np.full(d + 1, n * l2, dtype=np.float64)
    alpha[d] = BIAS_PRIOR_PRECISION
    A = phi.T @ (z[:, None] * phi) + np.diag(alpha)

    eye = np.eye(d + 1)
    scale = max(float(np.trace(A)) / (d + 1), 1e-12)
    for jitter in _JITTERS:
        try:
            L = np.linalg.cholesky(A + jitter * scale * eye)
            cov = np.linalg.solve(L.T, np.linalg.solve(L, eye))
            if np.all(np.isfinite(cov)):
                return cov
        except np.linalg.LinAlgError:
            continue
    logger.warning("Laplace Hessian not invertible; serving without uncertainty")
    return None


def predictive_logit_var(fz, cov) -> float:
    """s^2 = f~^T A^-1 f~ for a standardized feature row (bias-augmented)."""
    f = np.append(np.asarray(fz, dtype=np.float64), 1.0)
    return float(max(f @ cov @ f, 0.0))


def moderated_prob(m: float, s2: float) -> float:
    """MacKay's moderated sigmoid: the Gaussian-logit predictive integral
    approximated by scaling the mean logit with kappa = 1/sqrt(1 + pi s^2/8)."""
    kappa = 1.0 / math.sqrt(1.0 + math.pi * max(s2, 0.0) / 8.0)
    z = max(min(kappa * m, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))
