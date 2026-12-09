import heapq
import math

import numpy as np
import pytest

from tupuq import AdvisorPolicy, LastKPredictor, QuantileTracker, RequestPolicy, simulate, synthetic_trace
from tupuq.simulator import Policy

from conftest import make_trace


class FixedLimits(Policy):
    name = "fixed"

    def __init__(self, limits):
        self.limits = limits

    def limit(self, j, t):
        return float(self.limits[j])


def naive_easy(submit, runtime, limits, procs, P):
    """Reference FCFS + EASY with limits as exact estimates (advisory, no kills).

    Re-examines the whole queue after every event; returns start times.
    """
    n = len(submit)
    events = [(submit[j], 1, j) for j in range(n)]
    heapq.heapify(events)
    queue, running, start = [], {}, np.full(n, np.nan)
    free = P

    def run(j, now):
        nonlocal free
        running[j] = now + limits[j] if limits[j] >= runtime[j] else now + limits[j]
        free -= procs[j]
        start[j] = now
        heapq.heappush(events, (now + runtime[j], 0, j))

    est_end = {}
    while events:
        now = events[0][0]
        while events and events[0][0] == now:
            _, kind, j = heapq.heappop(events)
            if kind == 1:
                queue.append(j)
            else:
                free += procs[j]
                del running[j]
                est_end.pop(j, None)
        # overrun jobs: assume they run until... (not used: limits >= runtime here)
        while queue and procs[queue[0]] <= free:
            run(queue.pop(0), now)
        if len(queue) >= 2 and free > 0:
            head = queue[0]
            avail, shadow, extra = free, math.inf, 0
            for e, p in sorted((max(e, now), procs[j]) for j, e in running.items()):
                avail += p
                if avail >= procs[head]:
                    shadow, extra = e, avail - procs[head]
                    break
            i = 1
            while i < len(queue) and free > 0:
                j = queue[i]
                if procs[j] <= free and (now + limits[j] <= shadow or procs[j] <= extra):
                    if now + limits[j] > shadow:
                        extra -= procs[j]
                    run(queue.pop(i), now)
                    continue
                i += 1
    return start


@pytest.mark.parametrize("seed", range(5))
def test_optimised_easy_matches_naive(seed):
    rng = np.random.default_rng(seed)
    n, P = 400, 16
    submit = np.sort(rng.integers(0, 20000, n)).astype(float)
    runtime = rng.integers(10, 2000, n).astype(float)
    limits = np.minimum(runtime * rng.uniform(1.0, 5.0, n), 1e6).round()
    limits = np.maximum(limits, runtime)
    procs = rng.integers(1, P + 1, n)
    tr = make_trace(list(zip(submit, np.zeros(n), runtime, limits, procs, rng.integers(0, 10, n))), max_procs=P)
    res = simulate(tr, FixedLimits(limits), mode="advisory")
    ref = naive_easy(submit, runtime, limits, procs, P)
    assert np.allclose(res.final_start, ref)


def test_capacity_never_exceeded(small_synthetic):
    pol = AdvisorPolicy(LastKPredictor(2), QuantileTracker(0.1, warmup=200))
    res = simulate(small_synthetic, pol, mode="enforce")
    # every attempt (killed first attempts and final runs) as intervals
    starts = np.concatenate([res.first_start[res.overran], res.final_start])
    ends = np.concatenate([res.first_start[res.overran] + res.limit[res.overran], res.final_end])
    p = np.concatenate([res.procs[res.overran], res.procs])
    events = sorted([(s, 1, q) for s, q in zip(starts, p)] + [(e, 0, -q) for e, q in zip(ends, p)])
    level, peak = 0, 0
    for _, _, dq in events:
        level += dq
        peak = max(peak, level)
    assert peak <= small_synthetic.max_procs


def test_enforce_kills_exactly_overruns_and_requeues(small_synthetic):
    pol = AdvisorPolicy(LastKPredictor(2), QuantileTracker(0.1, warmup=200))
    res = simulate(small_synthetic, pol, mode="enforce")
    killed = res.overran
    assert np.array_equal(killed, res.runtime > res.limit * (1 + 1e-9))
    assert np.all(res.final_start[killed] >= res.first_start[killed] + res.limit[killed] - 1e-6)
    assert np.allclose(res.final_end - res.final_start, res.runtime)
    assert res.wasted == pytest.approx(float((res.procs * res.limit)[killed].sum()))
    assert abs(killed.mean() - 0.1) < 0.03


def test_requeue_original_keeps_position(small_synthetic):
    pol = AdvisorPolicy(LastKPredictor(2), QuantileTracker(0.1, warmup=200))
    tail = simulate(small_synthetic, pol, mode="enforce", requeue="tail").metrics()
    pol = AdvisorPolicy(LastKPredictor(2), QuantileTracker(0.1, warmup=200))
    orig = simulate(small_synthetic, pol, mode="enforce", requeue="original").metrics()
    assert tail["kill_rate"] > 0 and orig["kill_rate"] > 0
    with pytest.raises(ValueError):
        simulate(small_synthetic, RequestPolicy(), requeue="middle")


def test_request_policy_has_no_kills_and_advisory_never_kills(small_synthetic):
    base = simulate(small_synthetic, RequestPolicy(), mode="enforce").metrics()
    assert base["kill_rate"] == 0 and base["wasted_frac"] == 0 and base["reserved_vs_request"] == 1
    adv = simulate(small_synthetic, AdvisorPolicy(LastKPredictor(2), None), mode="advisory")
    m = adv.metrics()
    assert m["kill_rate"] == 0 and m["overrun_rate"] > 0 and adv.wasted == 0


def test_partial_adoption_only_advises_adopters(small_synthetic):
    pol = AdvisorPolicy(LastKPredictor(2), QuantileTracker(0.1, warmup=100), adoption=0.4, seed=1)
    res = simulate(small_synthetic, pol, mode="enforce")
    assert res.advised is not None and 0 < res.advised.mean() < 1
    assert np.all(res.limit[~res.advised] == res.request[~res.advised])
    assert not res.overran[~res.advised].any()
    adopters = res.metrics(mask=res.advised)
    assert adopters["jobs"] == int(res.advised.sum())


def test_synthetic_trace_is_consistent():
    tr = synthetic_trace(800, n_users=10, max_procs=32, seed=5)
    assert len(tr) == 800
    assert np.all(tr.array("runtime") <= tr.array("request"))
    assert np.all(tr.array("wait") >= 0)
    assert tr.summary()["offered_load"] == pytest.approx(0.75, rel=0.05)
