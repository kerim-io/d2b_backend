"""Tests for services.em.location_gmm — weighted GMM location modes."""

import math

import numpy as np

from services.em.location_gmm import (
    SIGMA_FLOOR_M,
    _fit_gmm,
    fit_location_modes,
    primary_origin,
)

BASEL = (47.56, 7.59)
LONDON = (51.51, -0.13)


def _haversine_m(a, b):
    lat1, lng1 = math.radians(a[0]), math.radians(a[1])
    lat2, lng2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlng = lat2 - lat1, lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(h))


def _noisy_cluster(rng, center, n, lat_std=0.002, lng_std=0.003):
    lats = center[0] + rng.normal(0.0, lat_std, n)
    lngs = center[1] + rng.normal(0.0, lng_std, n)
    return list(zip(lats.tolist(), lngs.tolist()))


def test_two_distant_clusters_recovered():
    rng = np.random.default_rng(42)
    basel_pts = _noisy_cluster(rng, BASEL, 12)
    london_pts = _noisy_cluster(rng, LONDON, 9)
    basel_w = rng.uniform(0.4, 1.5, 12).tolist()
    london_w = rng.uniform(0.4, 1.5, 9).tolist()

    modes = fit_location_modes(basel_pts + london_pts, basel_w + london_w, max_k=3)

    assert len(modes) == 2
    assert math.isclose(sum(m["share"] for m in modes), 1.0, abs_tol=1e-9)
    assert modes[0]["share"] >= modes[1]["share"]

    by_center = {}
    for center in (BASEL, LONDON):
        best = min(modes, key=lambda m: _haversine_m((m["lat"], m["lng"]), center))
        assert _haversine_m((best["lat"], best["lng"]), center) < 2000.0
        by_center[center] = best
    assert by_center[BASEL] is not by_center[LONDON]

    total = sum(basel_w) + sum(london_w)
    assert abs(by_center[BASEL]["share"] - sum(basel_w) / total) < 0.12
    assert abs(by_center[LONDON]["share"] - sum(london_w) / total) < 0.12


def test_single_tight_cluster_is_one_mode_near_weighted_mean():
    rng = np.random.default_rng(3)
    pts = _noisy_cluster(rng, BASEL, 10, lat_std=0.001, lng_std=0.001)
    w = rng.uniform(0.2, 2.0, 10)

    modes = fit_location_modes(pts, w.tolist(), max_k=3)

    assert len(modes) == 1
    assert modes[0]["share"] == 1.0
    lat_mean = float(np.dot(w, [p[0] for p in pts]) / w.sum())
    lng_mean = float(np.dot(w, [p[1] for p in pts]) / w.sum())
    assert _haversine_m((modes[0]["lat"], modes[0]["lng"]), (lat_mean, lng_mean)) < 500.0


def test_recent_heavy_weights_win_primary_origin():
    rng = np.random.default_rng(11)
    old_pts = _noisy_cluster(rng, BASEL, 12)
    recent_pts = _noisy_cluster(rng, LONDON, 5)
    weights = [0.2] * 12 + [1.0] * 5

    origin = primary_origin(fit_location_modes(old_pts + recent_pts, weights, max_k=3))

    assert origin is not None
    assert _haversine_m(origin, LONDON) < 2000.0
    assert _haversine_m(origin, LONDON) < _haversine_m(origin, BASEL)


def test_weighted_loglik_monotone_non_decreasing():
    rng = np.random.default_rng(5)
    xy = np.vstack([
        rng.normal([0.0, 0.0], 300.0, (10, 2)),
        rng.normal([5000.0, 3000.0], 300.0, (8, 2)),
    ])
    w = rng.uniform(0.1, 2.0, 18)

    for k in (1, 2, 3):
        fit = _fit_gmm(xy, w, k, seed=7)
        path = fit["loglik_path"]
        assert len(path) >= 1
        for prev, cur in zip(path, path[1:]):
            assert cur >= prev - 1e-6
        assert fit["loglik"] == path[-1]


def test_degenerate_inputs():
    assert fit_location_modes([], []) == []
    assert primary_origin([]) is None

    single = fit_location_modes([BASEL], [0.7])
    assert len(single) == 1
    assert single[0]["lat"] == BASEL[0]
    assert single[0]["lng"] == BASEL[1]
    assert single[0]["share"] == 1.0
    assert single[0]["sigma_m"] == SIGMA_FLOOR_M
    assert primary_origin(single) == BASEL

    identical = fit_location_modes([BASEL] * 6, [0.5, 1.0, 2.0, 0.1, 0.3, 0.9], max_k=3)
    assert len(identical) == 1
    assert identical[0]["share"] == 1.0
    assert _haversine_m((identical[0]["lat"], identical[0]["lng"]), BASEL) < 1.0
    assert identical[0]["sigma_m"] == SIGMA_FLOOR_M

    negligible = fit_location_modes([BASEL, LONDON], [1e-12, 1e-12])
    assert len(negligible) == 1
    assert negligible[0]["share"] == 1.0
