import heapq
import math

import numpy as np
import pytest

from tupuq import (
    INF,
    DelayedACI,
    FixedFactor,
    GroupQuantileTracker,
    NoCalibration,
    QuantileTracker,
    RollingConformal,
    StaticConformal,
    conformal_quantile,
    make_calibrator,
)


def test_conformal_quantile_rank():
    scores = np.arange(1, 101, dtype=float)  # 1..100
    # ceil(101 * 0.9) = 91 -> 91st smallest
    assert conformal_quantile(scores, 0.1) == 91.0
    assert conformal_quantile(scores[:5], 0.1) == INF  # too few scores for 90%
    assert conformal_quantile([], 0.1) == INF
    assert conformal_quantile(scores, 1.0) == -INF


def run_stream(cal, scores, delays, return_k=False):
    """Feed a calibrator a stream of scores whose outcomes arrive after `delays` steps.

    Returns the error indicators of every decision (and, with ``return_k``, the
    largest number of decisions awaiting feedback). Outcomes due at step t are
    delivered before the decision at step t.
    """
    heap, errs, k = [], [], 0
    for t, (s, d) in enumerate(zip(scores, delays)):
        while heap and heap[0][0] <= t:
            _, j, sj, ej = heapq.heappop(heap)
            cal.update(j, sj, ej)
        q = cal.decide(t, 0)
        e = s > q
        errs.append(e)
        heapq.heappush(heap, (t + d, t, s, e))
        k = max(k, len(heap))
    return (np.array(errs), k) if return_k else np.array(errs)


def test_split_conformal_coverage_exchangeable(rng):
    scores = rng.normal(size=20000)
    errs = run_stream(StaticConformal(0.1, n_cal=1000), scores, np.ones(20000, dtype=int))
    active = errs[1001:]
    assert abs(active.mean() - 0.1) < 0.02


def test_rolling_conformal_coverage(rng):
    scores = rng.normal(size=20000)
    errs = run_stream(RollingConformal(0.1, window=1000, min_obs=200), scores, rng.integers(1, 50, 20000))
    assert abs(errs[2000:].mean() - 0.1) < 0.015


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tracker_bound_under_adversarial_delays(seed):
    """Proposition 1 holds for drifting scores with outcome-dependent delays."""
    rng = np.random.default_rng(seed)
    T, alpha, eta, B, q1 = 30000, 0.05, 0.05, 6.0, 0.0
    # Drifting, bounded scores; large scores (would-be kills) report late.
    trend = np.concatenate([np.linspace(-3, 3, T // 2), np.linspace(3, -2, T - T // 2)])
    scores = np.clip(trend + rng.normal(scale=1.5, size=T), -B, B)
    delays = (1 + np.floor(20 * np.exp(scores / 2))).astype(int)
    errs, K = run_stream(QuantileTracker(alpha, eta=eta, q0=q1), scores, delays, return_k=True)
    upper = max(B - q1, 0) / (eta * T) + (1 - alpha) * (K + 1) / T
    lower = max(q1 + B, 0) / (eta * T) + alpha * (K + 1) / T
    assert -lower <= errs.mean() - alpha <= upper
    assert abs(errs.mean() - alpha) < 0.01  # and in practice far tighter


def test_tracker_bound_is_attained_by_worst_case_delays():
    """The (K + 1)/T delay term is needed: feedback held back while q is low."""
    T, alpha, eta, K = 2000, 0.1, 0.5, 40
    cal = QuantileTracker(alpha, eta=eta, q0=0.0)
    errs, k = run_stream(cal, np.full(T, 1.0), np.full(T, K), return_k=True)
    assert k == K
    excess = errs.mean() - alpha
    assert 0 < excess <= max(1.0 - 0.0, 0) / (eta * T) + (1 - alpha) * (K + 1) / T


def test_tracker_warm_start_uses_requests_first(rng):
    cal = QuantileTracker(0.1, warmup=50)
    for j in range(49):
        assert cal.decide(j, 0) == INF
        cal.update(j, float(rng.normal()), False)
    assert cal.decide(49, 0) == INF
    cal.update(49, 0.0, False)
    assert math.isfinite(cal.decide(50, 0))


def test_aci_tracks_shifted_distribution(rng):
    scores = np.concatenate([rng.normal(size=10000), rng.normal(loc=2.0, size=10000)])
    errs = run_stream(DelayedACI(0.1, gamma=0.01, window=500, min_obs=100), scores, rng.integers(1, 20, 20000))
    assert abs(errs[10500:].mean() - 0.1) < 0.02


def test_group_tracker_controls_each_group(rng):
    cal = GroupQuantileTracker(0.1, eta=0.05, warmup=200, min_obs=20)
    heap, errs, groups = [], [], []
    for t in range(40000):
        g = int(rng.integers(0, 4))
        s = rng.normal(loc=2.0 * g)  # groups differ a lot
        while heap and heap[0][0] <= t:
            _, j, sj, ej = heapq.heappop(heap)
            cal.update(j, sj, ej)
        q = cal.decide(t, g)
        e = s > q
        errs.append(e)
        groups.append(g)
        heapq.heappush(heap, (t + int(rng.integers(1, 30)), t, s, e))
    errs, groups = np.array(errs), np.array(groups)
    for g in range(4):
        assert abs(errs[(groups == g) & (np.arange(40000) > 5000)].mean() - 0.1) < 0.02


def test_fixed_and_none():
    assert NoCalibration().decide(0, 0) == 0.0
    assert FixedFactor(2.0).decide(0, 0) == pytest.approx(math.log(2.0))


def test_make_calibrator():
    assert isinstance(make_calibrator("tracker", 0.05), QuantileTracker)
    assert isinstance(make_calibrator("x3", 0.05), FixedFactor)
    assert not make_calibrator("rolling-oracle", 0.05).deployable
    with pytest.raises(ValueError):
        make_calibrator("nope", 0.05)
    with pytest.raises(ValueError):
        QuantileTracker(1.5)
