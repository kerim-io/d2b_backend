"""Synthetic-data tests for services.em.matching_em.

Ground truth: pair affinities A come from a known linear prior over four
features; a type-t event lands on a pair at most ONCE, with probability
proportional to exp(-(A - y_t)^2 / (2 sigma_t^2)), so each type's events
cluster around its true observation value. Two design constraints follow
from the model's structure (see the module docstring):

- At-most-once emission: the calibrated model gives every event of a type
  the identical value y_t, so duplicated same-type events on one pair make
  the marginal likelihood unbounded as sigma_t -> 0 and EM dives straight
  into the collapse guard.
- The feature prior is the only external anchor for the event values, so
  the init weights are set near the generating weights and the calibration
  tests read the informative transient (CAL_ITERS small); the deliberately
  wrong quantity under test is the evidence table.
"""

import math

import numpy as np

from services.em.matching_em import calibrate_matching, evaluate_matching_timesplit

TRUE_TABLE = {
    "follow_at_venue": (2.0, 0.5),
    "follow_elsewhere": (1.0, 0.8),
    "bounce_invite_declined": (-1.5, 0.9),
    "exposure_no_action": (-0.6, 1.1),
}
# Deliberately wrong: values flattened ~3x (order kept), sigmas far too wide
INIT_TABLE = {
    "follow_at_venue": (0.6, 2.0),
    "follow_elsewhere": (0.3, 2.0),
    "bounce_invite_declined": (-0.4, 2.0),
    "exposure_no_action": (0.1, 2.0),
}
TRUE_W = (1.6, 1.1, 1.3, 0.9)
TRUE_B = 0.0
INIT_W = (1.3, 1.3, 1.3, 1.3)
INIT_B = 0.1
A_NOISE = 0.5
P_EMIT = 0.9    # peak per-type emission probability, at A == y_t
CAL_ITERS = 2

# The eval's baseline: a badly hand-set table (ordering scrambled) with
# decent-but-shrunk prior weights — the scenario calibration exists to fix
EVAL_TABLE = {
    "follow_at_venue": (0.3, 2.0),
    "follow_elsewhere": (0.0, 2.0),
    "bounce_invite_declined": (0.4, 2.0),
    "exposure_no_action": (-0.2, 2.0),
}
EVAL_W = (1.0, 0.7, 0.8, 0.6)
EVAL_B = 0.2


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gen_pairs(rng, n_pairs, fixed_d=None, split_ts=None):
    """Draw (evidence, pair_features, affinity) from the true model.

    fixed_d / random d -> evidence entries are (etype, d) for calibrate;
    split_ts -> entries are (etype, ts) with ts uniform in [0, split_ts]
    for the time-split evaluator.
    """
    evidence, feats, affinity = {}, {}, {}
    for k in range(n_pairs):
        pair = (2 * k, 2 * k + 1)
        f = rng.uniform(-1.0, 1.0, 4)
        a = float(rng.normal(TRUE_B + float(np.dot(TRUE_W, f)), A_NOISE))
        events = []
        for etype, (y_t, s_t) in TRUE_TABLE.items():
            p = P_EMIT * math.exp(-((a - y_t) ** 2) / (2.0 * s_t * s_t))
            if rng.random() < p:
                if split_ts is not None:
                    events.append((etype, float(rng.uniform(0.0, split_ts))))
                elif fixed_d is not None:
                    events.append((etype, fixed_d))
                else:
                    events.append((etype, float(rng.uniform(0.5, 1.0))))
        if events:
            evidence[pair] = events
            feats[pair] = tuple(float(x) for x in f)
            affinity[pair] = a
    return evidence, feats, affinity


def test_calibration_moves_supported_y_toward_truth():
    rng = np.random.default_rng(42)
    evidence, feats, _ = _gen_pairs(rng, 300, fixed_d=1.0)

    support = {t: 0.0 for t in INIT_TABLE}
    for events in evidence.values():
        for etype, d in events:
            support[etype] += d
    assert all(s >= 8 for s in support.values())

    out = calibrate_matching(evidence, feats, INIT_TABLE, INIT_W, INIT_B,
                             iters=CAL_ITERS)
    assert out is not None
    assert out["n_pairs"] == len(evidence)
    assert set(out["evidence_table"]) == set(INIT_TABLE)
    assert len(out["weights"]) == 4
    for etype, (y_true, _) in TRUE_TABLE.items():
        y_init = INIT_TABLE[etype][0]
        y_fit = out["evidence_table"][etype][0]
        assert abs(y_fit - y_true) < abs(y_init - y_true), (
            f"{etype}: fit {y_fit:.3f} not closer to {y_true} than init {y_init}"
        )


def test_loglik_path_monotone_nondecreasing():
    rng = np.random.default_rng(7)
    evidence, feats, _ = _gen_pairs(rng, 300, fixed_d=1.0)
    out = calibrate_matching(evidence, feats, INIT_TABLE, INIT_W, INIT_B)
    assert out is not None
    path = np.asarray(out["loglik_path"])
    # collapse guard may stop before the full 30 iterations
    assert 2 <= path.size <= 31
    assert np.all(np.isfinite(path))
    assert np.all(np.diff(path) >= -1e-6)
    # the guarantee only holds while no clip binds — confirm none did
    for y_fit, s_fit in out["evidence_table"].values():
        assert -3.0 < y_fit < 3.0
        assert 0.15 < s_fit < 3.0


def test_returns_none_below_min_total_pairs():
    rng = np.random.default_rng(3)
    evidence, feats, _ = _gen_pairs(rng, 60, fixed_d=1.0)
    assert len(evidence) >= 40

    small = dict(list(evidence.items())[:10])
    assert calibrate_matching(small, feats, INIT_TABLE, INIT_W, INIT_B) is None

    # evidenced pairs without features do not count toward the minimum
    some = dict(list(evidence.items())[:40])
    few_feats = {p: feats[p] for p in list(some)[:10]}
    assert calibrate_matching(some, few_feats, INIT_TABLE, INIT_W, INIT_B) is None


def test_thin_event_type_keeps_init_values():
    rng = np.random.default_rng(11)
    evidence, feats, _ = _gen_pairs(rng, 200, fixed_d=1.0)
    init = dict(INIT_TABLE)
    init["close_friend"] = (2.8, 0.5)
    first = next(iter(evidence))
    evidence[first] = evidence[first] + [("close_friend", 1.0)] * 3

    out = calibrate_matching(evidence, feats, init, INIT_W, INIT_B,
                             iters=CAL_ITERS)
    assert out is not None
    assert out["evidence_table"]["close_friend"] == (2.8, 0.5)


def test_timesplit_eval_calibrated_not_worse():
    rng = np.random.default_rng(7)
    split_ts = 90.0 * 86400.0
    evidence, feats, affinity = _gen_pairs(rng, 250, split_ts=split_ts)

    follows = {}
    for pair, a in affinity.items():
        if rng.random() < _phi((a - 1.0) / 0.6):
            follows[pair] = split_ts + float(rng.uniform(1.0, 86400.0))

    res = evaluate_matching_timesplit(
        evidence, feats, follows, split_ts,
        EVAL_TABLE, EVAL_W, EVAL_B,
        decay_fn=lambda age: math.exp(-age / (90.0 * 86400.0)),
    )
    assert res is not None
    assert res["n_candidates"] >= 20
    assert res["n_positives"] >= 5
    assert 0.0 <= res["auc_baseline"] <= 1.0
    assert 0.0 <= res["auc_calibrated"] <= 1.0
    assert 0.0 <= res["precision_at_10_baseline"] <= 1.0
    assert 0.0 <= res["precision_at_10_calibrated"] <= 1.0
    assert res["auc_calibrated"] >= res["auc_baseline"] - 0.02


def test_timesplit_eval_none_without_positives():
    rng = np.random.default_rng(23)
    split_ts = 90.0 * 86400.0
    evidence, feats, _ = _gen_pairs(rng, 100, split_ts=split_ts)
    res = evaluate_matching_timesplit(
        evidence, feats, {}, split_ts,
        EVAL_TABLE, EVAL_W, EVAL_B,
        decay_fn=lambda age: math.exp(-age / (90.0 * 86400.0)),
    )
    assert res is None
