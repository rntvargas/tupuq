"""Open-loop (shadow-mode) replay of a trace in event time.

The replay walks through jobs in submission order and delivers outcomes only
when they would have been observable: a finished job's runtime becomes known
at its historical end time (``start + runtime``); with ``feedback = "early"``
an error is also known when the job crosses its recommended limit. Jobs keep
their historical start times, so the replay measures what a walltime advisor
*would* have done without changing the schedule (shadow mode). Closed-loop
effects are measured by :func:`tupuq.simulator.simulate`.

The work is split in two passes, which is exact in open loop because finish
times do not depend on the limits:

1. :func:`predict_online` produces leakage-safe predictions ``yhat``;
2. :func:`replay` runs any number of calibrators on those predictions.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calibrators import INF, Calibrator
from .history import History
from .predictors import Predictor
from .trace import Trace

__all__ = ["predict_online", "replay", "ReplayResult", "OnlineState", "limit_from_q", "exceeds"]


#: Relative tolerance below which a runtime is not considered to exceed its limit
#: (guards against round-off in ``exp(log(x))``).
OVERRUN_RTOL = 1e-9


def exceeds(runtime: float, limit: float) -> bool:
    """Whether a job of this runtime is killed by this limit."""
    return runtime > limit * (1.0 + OVERRUN_RTOL)


def limit_from_q(yhat: float, request: float, q: float, min_limit: float) -> float:
    """``min(request, max(min_limit, yhat * exp(q)))``, with q = +inf giving the request."""
    if q == INF:
        return request
    if q == -INF:
        return min(min_limit, request)
    return min(request, max(min_limit, yhat * math.exp(min(q, 700.0))))


@dataclass
class OnlineState:
    """What :func:`predict_online` knows after the last job: used to advise new jobs."""

    hist: History
    predictor: Predictor
    user_codes: dict
    t_last: float


def predict_online(trace: Trace, predictor: Predictor, *, min_limit: float = 60.0, return_state: bool = False):
    """Predict every job's runtime using only jobs finished before its submission.

    Returns predictions clipped to ``[min_limit, request]``. With
    ``return_state=True`` it also returns an :class:`OnlineState` in which
    every job of the trace has finished, ready to advise a new submission
    (the history has one spare slot, code ``n_users``, for an unseen user).
    """
    n = len(trace)
    users, n_users = trace.user_codes()
    submit = trace.array("submit")
    runtime = trace.array("runtime")
    request = trace.array("request")
    end = trace.start + runtime
    log_r = np.log(runtime)
    log_req = np.log(request)
    log_procs = np.log(trace.array("procs"))
    queue = trace.array("queue")

    hist = History(n_users + int(return_state), k_last=max(2, predictor.k_last), epoch_offset=trace.epoch_offset)
    predictor.reset(n + int(return_state), n_users + int(return_state))
    batchable = hasattr(predictor, "batch_mode")
    if batchable:
        predictor.batch_mode = True
    yhat = np.full(n, np.nan)
    heap: list[tuple[float, int]] = []
    try:
        for j in range(n):
            t = submit[j]
            while heap and heap[0][0] <= t:
                te, i = heapq.heappop(heap)
                hist.on_finish(users[i], log_r[i], log_r[i] - log_req[i])
                predictor.on_finish(i, te, log_r[i])
            predictor.maybe_update(t, yhat)
            u = users[j]
            f = hist.features(u, t, log_req[j], log_procs[j], queue[j]) if predictor.needs_features else None
            yhat[j] = predictor.predict(j, t, hist, u, request[j], f)
            hist.on_submit(u, t)
            heapq.heappush(heap, (end[j], j))
        predictor.flush(yhat)
    finally:
        if batchable:
            predictor.batch_mode = False
    if np.isnan(yhat).any():
        raise RuntimeError("some predictions were never produced")
    yhat = np.minimum(np.maximum(yhat, min_limit), request)
    if not return_state:
        return yhat
    while heap:  # the whole trace is in the past now: deliver every outcome
        te, i = heapq.heappop(heap)
        hist.on_finish(users[i], log_r[i], log_r[i] - log_req[i])
        predictor.on_finish(i, te, log_r[i])
    labels = pd.factorize(trace.jobs["user"], sort=False)[1]
    state = OnlineState(hist, predictor, {lab: k for k, lab in enumerate(labels)}, float(submit[-1]) if n else 0.0)
    return yhat, state


@dataclass
class ReplayResult:
    """Limits, errors and offsets of each calibrator over one trace."""

    trace: str
    alpha: float | None
    yhat: np.ndarray
    submit: np.ndarray
    runtime: np.ndarray
    request: np.ndarray
    procs: np.ndarray
    users: np.ndarray
    limits: dict[str, np.ndarray] = field(default_factory=dict)
    errors: dict[str, np.ndarray] = field(default_factory=dict)
    q: dict[str, np.ndarray] = field(default_factory=dict)
    deployable: dict[str, bool] = field(default_factory=dict)
    feedback: dict[str, str] = field(default_factory=dict)
    max_in_flight: dict[str, int] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return list(self.limits)

    def kill_rate(self, name: str) -> float:
        return float(self.errors[name].mean())

    def rolling_kill_rate(self, name: str, window: int = 1000) -> np.ndarray:
        """Kill rate over the last ``window`` decisions (NaN before the first full window)."""
        e = self.errors[name].astype(float)
        out = np.full(e.size, np.nan)
        if e.size >= window:
            c = np.concatenate([[0.0], np.cumsum(e)])
            out[window - 1 :] = (c[window:] - c[:-window]) / window
        return out

    def user_kill_rates(self, name: str, min_jobs: int = 50) -> np.ndarray:
        """Kill rate of each user with at least ``min_jobs`` jobs."""
        df = pd.DataFrame({"u": self.users, "e": self.errors[name]})
        g = df.groupby("u")["e"].agg(["mean", "size"])
        return g.loc[g["size"] >= min_jobs, "mean"].to_numpy(float)

    def bound(self, name: str, eta: float, min_limit: float = 60.0) -> float:
        """Proposition 1 for a tracker: the most its kill rate over tracked decisions can exceed alpha.

        ``max(B - q1, 0) / (eta T) + (1 - alpha)(K + 1) / T`` with
        ``B = log(max request / min_limit)`` (no score can exceed it, since
        predictions are at least ``min_limit``), q1 the first tracked offset,
        T the number of tracked decisions and K the largest number of
        decisions awaiting feedback.
        """
        q = self.q[name]
        tracked = np.isfinite(q)
        T = int(tracked.sum())
        if T == 0 or self.alpha is None:
            return float("nan")
        q1 = float(q[tracked][0])
        B = math.log(float(self.request.max()) / min_limit)
        K = self.max_in_flight[name]
        return max(B - q1, 0.0) / (eta * T) + (1.0 - self.alpha) * (K + 1) / T

    def metrics(self, name: str, window: int = 1000, min_jobs: int = 50) -> dict:
        """Kill-rate and efficiency metrics for one calibrator."""
        L, e = self.limits[name], self.errors[name]
        R, req, p = self.runtime, self.request, self.procs
        own_limit = R >= req
        roll = self.rolling_kill_rate(name, window)
        users = self.user_kill_rates(name, min_jobs)
        a = self.alpha if self.alpha is not None else float("nan")
        covered = ~e
        slack_req = float((p * (req - R)).sum())
        return {
            "calibrator": name,
            "deployable": self.deployable.get(name, True),
            "kill_rate": float(e.mean()),
            "kill_rate_not_own_limit": float(e[~own_limit].mean()) if (~own_limit).any() else float("nan"),
            "worst_window": float(np.nanmax(roll)) if np.isfinite(roll).any() else float("nan"),
            "share_windows_above_2alpha": float(np.nanmean(roll[np.isfinite(roll)] > 2 * a)) if np.isfinite(roll).any() else float("nan"),
            "user_p90": float(np.quantile(users, 0.9)) if users.size else float("nan"),
            "users_above_2alpha": float(np.mean(users > 2 * a)) if users.size else float("nan"),
            "reserved_vs_request": float((p * L).sum() / (p * req).sum()),
            "slack_removed": 1.0 - float((p * (L - R))[covered].sum()) / slack_req if slack_req > 0 else float("nan"),
            "kill_waste": float((p * L)[e].sum() / (p * R).sum()),
            "median_limit_over_runtime": float(np.median(L[covered] / R[covered])) if covered.any() else float("nan"),
        }

    def table(self, **kwargs) -> pd.DataFrame:
        return pd.DataFrame([self.metrics(n, **kwargs) for n in self.names]).set_index("calibrator")


def replay(
    trace: Trace,
    yhat: np.ndarray,
    calibrators: dict[str, Calibrator],
    *,
    min_limit: float = 60.0,
    drain: bool = True,
) -> ReplayResult:
    """Run each calibrator over the trace in event time (shadow mode).

    Calibrators do not interact in open loop, so each one is replayed on its
    own event stream. Ties are resolved in favour of information: an outcome
    observable at time t is delivered before the decision at time t. With
    ``drain=True`` outcomes still pending after the last submission are
    delivered at the end, so each calibrator is ready to advise new jobs.
    """
    n = len(trace)
    yhat = np.asarray(yhat, dtype=float)
    if yhat.shape != (n,):
        raise ValueError("yhat must have one prediction per job")
    users, _ = trace.user_codes()
    submit = trace.array("submit")
    start = trace.start
    runtime = trace.array("runtime")
    request = trace.array("request")
    procs = trace.array("procs")
    score = np.log(runtime) - np.log(yhat)

    alphas = [c.alpha for c in calibrators.values() if c.alpha is not None]
    result = ReplayResult(
        trace=trace.name,
        alpha=alphas[0] if alphas else None,
        yhat=yhat,
        submit=submit,
        runtime=runtime,
        request=request,
        procs=procs,
        users=users,
    )
    for name, cal in calibrators.items():
        cal.reset()
        mode = cal.feedback
        L = np.empty(n)
        err = np.zeros(n, dtype=bool)
        qs = np.empty(n)
        heap: list[tuple[float, int, int]] = []
        seq = 0
        max_in_flight = 0
        for j in range(n):
            t = submit[j]
            while heap and heap[0][0] <= t:
                _, _, i = heapq.heappop(heap)
                cal.update(i, score[i], err[i])
            q = cal.decide(j, users[j])
            lim = limit_from_q(yhat[j], request[j], q, min_limit)
            e = exceeds(runtime[j], lim)
            L[j], err[j], qs[j] = lim, e, q
            if mode == "oracle":
                cal.update(j, score[j], e)
                continue
            tf = start[j] + (min(runtime[j], lim) if mode == "early" else runtime[j])
            heapq.heappush(heap, (tf, seq, j))
            seq += 1
            if len(heap) > max_in_flight:
                max_in_flight = len(heap)
        if drain:  # deliver outcomes still in flight, leaving the calibrator up to date
            while heap:
                _, _, i = heapq.heappop(heap)
                cal.update(i, score[i], err[i])
        result.limits[name] = L
        result.errors[name] = err
        result.q[name] = qs
        result.deployable[name] = cal.deployable
        result.feedback[name] = mode
        result.max_in_flight[name] = max_in_flight
    return result
