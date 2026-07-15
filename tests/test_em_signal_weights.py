"""Tests for services.em.signal_weights (semi-supervised Dawid–Skene EM).

Synthetic generative world: each (user, place) pair is latently liked with
probability 0.4. 'checkin' (strong anchor) fires on half the liked pairs,
'view_good' fires mostly on liked pairs, 'view_noise' fires independently
of liking, 'rare_view' fires on too few pairs to be learnable.
"""

import numpy as np
import pytest

from services.em import signal_weights
from services.em.signal_weights import learn_signal_weights

DEFAULTS = {
    "checkin": 1.0,
    "bounce_attended": 1.5,
    "view_good": 0.25,
    "view_noise": 0.2,
    "rare_view": 0.3,
}


def _synthetic_observations(n_users=60, n_places=40, n_pairs=600, seed=42):
    rng = np.random.default_rng(seed)
    seen = set()
    obs = []
    while len(seen) < n_pairs:
        u = int(rng.integers(0, n_users))
        p = int(rng.integers(0, n_places))
        if (u, p) in seen:
            continue
        seen.add((u, p))
        pid = f"place_{p}"
        liked = rng.random() < 0.4
        if liked and rng.random() < 0.5:
            obs.append((u, pid, "checkin"))
        if liked and rng.random() < 0.15:
            obs.append((u, pid, "bounce_attended"))
        if rng.random() < (0.8 if liked else 0.1):
            obs.append((u, pid, "view_good"))
            if rng.random() < 0.5:
                obs.append((u, pid, "view_good"))  # duplicates must binarize
        if rng.random() < 0.3:
            obs.append((u, pid, "view_noise"))
    for u in range(3):  # below MIN_SIGNAL_PAIR_OCCURRENCES
        obs.append((u, "place_0", "rare_view"))
    obs.append((0, "place_1", "unknown_signal"))  # not in vocabulary: ignored
    return obs


@pytest.fixture(scope="module")
def learned():
    weights, diag = learn_signal_weights(
        _synthetic_observations(), DEFAULTS, return_diagnostics=True
    )
    return weights, diag


def test_no_fallback_on_rich_data(learned):
    _, diag = learned
    assert diag["fallback"] is None
    assert diag["n_pairs"] >= 200
    assert diag["n_anchored"] > 0


def test_good_signal_outweighs_noise(learned):
    weights, _ = learned
    assert weights["view_good"] > weights["view_noise"]


def test_strong_signals_keep_defaults_exactly(learned):
    weights, _ = learned
    assert weights["checkin"] == DEFAULTS["checkin"]
    assert weights["bounce_attended"] == DEFAULTS["bounce_attended"]


def test_thin_weak_signal_gets_default(learned):
    weights, _ = learned
    assert weights["rare_view"] == DEFAULTS["rare_view"]


def test_all_weights_within_clip_range(learned):
    weights, _ = learned
    assert set(weights) == set(DEFAULTS)
    for w in weights.values():
        assert 0.05 <= w <= 2.0


def test_loglik_monotone_nondecreasing(learned):
    _, diag = learned
    path = diag["loglik_path"]
    assert len(path) >= 2
    assert np.all(np.diff(path) >= -1e-6)
    assert np.all(np.diff(diag["objective_path"]) >= -1e-6)


def test_thin_data_returns_defaults():
    obs = [(u, "place_0", "checkin") for u in range(20)]
    obs += [(u, "place_0", "view_good") for u in range(20)]
    assert learn_signal_weights(obs, DEFAULTS) == DEFAULTS


def test_no_anchors_returns_defaults():
    obs = [(u, f"place_{u % 10}", "view_good") for u in range(300)]
    weights, diag = learn_signal_weights(
        obs, DEFAULTS, return_diagnostics=True
    )
    assert weights == DEFAULTS
    assert diag["fallback"] is not None


def test_last_diagnostics_mirror(learned):
    weights, diag = learn_signal_weights(
        _synthetic_observations(), DEFAULTS, return_diagnostics=True
    )
    assert signal_weights.last_diagnostics == diag
    assert weights == learned[0]  # deterministic given seeds
