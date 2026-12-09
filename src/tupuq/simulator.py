"""Closed-loop simulation: FCFS + EASY backfilling driven by walltime limits.

The simulator replays the arrival process of a trace on a machine with
``max_procs`` processors. When a job arrives, a :class:`Policy` assigns its
walltime limit; the scheduler uses limits as runtime estimates for
reservations and backfilling (EASY, Lifka 1995). Two modes are supported:

``mode="enforce"``
    the limit is enforced. A job whose runtime exceeds its limit is killed at
    the limit, its partial work is wasted, and it is resubmitted at once with
    the user's original request (which it always fits). With
    ``requeue="tail"`` the resubmission joins the end of the queue, like a new
    job; with ``requeue="original"`` it keeps its original queue position, like
    a requeued job that retains its priority.
``mode="advisory"``
    limits are only estimates (as in Tsafrir et al., 2007). A job that runs
    past its estimate keeps running; the scheduler then assumes it will run
    until its request.

Policies receive outcomes when the simulated jobs end, so their feedback
delays follow the simulated schedule, not the historical one.
"""

from __future__ import annotations

import bisect
import heapq
import math
from dataclasses import dataclass

import numpy as np

from .calibrators import Calibrator
from .history import History
from .predictors import Predictor
from .replay import exceeds, limit_from_q
from .trace import Trace

__all__ = ["Policy", "RequestPolicy", "AdvisorPolicy", "simulate", "SimResult"]

_END, _KILL, _CROSS, _ARRIVE = 0, 1, 2, 3


class Policy:
    """Assigns a walltime limit to each job at its (first) submission."""

    name = "policy"

    def reset(self, trace: Trace, users: np.ndarray, n_users: int) -> None:
        self.trace = trace
        self.users = users
        self.request = trace.array("request")

    def limit(self, j: int, t: float) -> float:
        raise NotImplementedError

    def on_cross(self, j: int, t: float) -> None:
        """Job ``j`` is still running at its limit (advisory mode)."""

    def on_kill(self, j: int, t: float) -> None:
        """Job ``j`` was killed at its limit (enforce mode)."""

    def on_finish(self, j: int, t: float, runtime: float, first_attempt: bool) -> None:
        """Job ``j`` finished normally after ``runtime`` seconds."""


class RequestPolicy(Policy):
    """The status quo: the limit is the user's request."""

    name = "request"

    def limit(self, j, t):
        return float(self.request[j])


class AdvisorPolicy(Policy):
    """A predictor plus a calibrator, learning online from simulated outcomes.

    With ``calibrator=None`` the prediction itself is the limit. With
    ``adoption < 1`` only a random share of users (drawn with ``seed``) follow
    the advice; the others keep their requests. Every finished job still
    feeds the history and the predictor, but only advised jobs feed the
    calibrator.
    """

    def __init__(
        self,
        predictor: Predictor,
        calibrator: Calibrator | None = None,
        *,
        min_limit: float = 60.0,
        adoption: float = 1.0,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        if not 0.0 <= adoption <= 1.0:
            raise ValueError("adoption must lie in [0, 1]")
        self.predictor = predictor
        self.calibrator = calibrator
        self.min_limit = float(min_limit)
        self.adoption = float(adoption)
        self.seed = int(seed)
        cal = calibrator.name if calibrator is not None else "uncalibrated"
        self.name = name or f"{predictor.name}+{cal}"

    def reset(self, trace, users, n_users):
        super().reset(trace, users, n_users)
        n = len(trace)
        self.log_req = np.log(self.request)
        self.log_procs = np.log(trace.array("procs"))
        self.queue = trace.array("queue")
        self.hist = History(n_users, k_last=max(2, self.predictor.k_last), epoch_offset=trace.epoch_offset)
        self.predictor.reset(n, n_users)
        if hasattr(self.predictor, "batch_mode"):
            self.predictor.batch_mode = False
        if self.calibrator is not None:
            self.calibrator.reset()
        self.yhat = np.full(n, np.nan)
        self.limits = np.full(n, np.nan)
        self._delivered = np.zeros(n, dtype=bool)
        rng = np.random.default_rng(self.seed)
        self.adopter_users = rng.random(n_users) < self.adoption if self.adoption < 1.0 else np.ones(n_users, dtype=bool)
        self.advised = self.adopter_users[users]

    def limit(self, j, t):
        u = self.users[j]
        req = float(self.request[j])
        if not self.advised[j]:
            self.hist.on_submit(u, t)
            self.yhat[j] = req
            self.limits[j] = req
            self._delivered[j] = True  # the calibrator never decided for this job
            return req
        self.predictor.maybe_update(t)
        f = self.hist.features(u, t, self.log_req[j], self.log_procs[j], self.queue[j]) if self.predictor.needs_features else None
        yhat = min(req, max(self.min_limit, self.predictor.predict(j, t, self.hist, u, req, f)))
        q = self.calibrator.decide(j, u) if self.calibrator is not None else 0.0
        L = limit_from_q(yhat, req, q, self.min_limit)
        self.hist.on_submit(u, t)
        self.yhat[j] = yhat
        self.limits[j] = L
        return L

    def _deliver(self, j: int, score: float, err: bool) -> None:
        if self.calibrator is not None and not self._delivered[j]:
            self._delivered[j] = True
            self.calibrator.update(j, score, err)

    def on_cross(self, j, t):
        # Error-only calibrators learn of the overrun now; others wait for the runtime.
        if self.calibrator is not None and self.calibrator.feedback == "early":
            self._deliver(j, math.log(self.request[j] / self.yhat[j]), True)

    def on_kill(self, j, t):
        # The runtime is censored at the limit: use the largest score it can have.
        self._deliver(j, math.log(self.request[j] / self.yhat[j]), True)

    def on_finish(self, j, t, runtime, first_attempt):
        u = self.users[j]
        log_r = math.log(runtime)
        self.hist.on_finish(u, log_r, log_r - self.log_req[j])
        self.predictor.on_finish(j, t, log_r)
        self._deliver(j, log_r - math.log(self.yhat[j]), exceeds(runtime, self.limits[j]))


@dataclass
class SimResult:
    """Per-job outcome of one closed-loop simulation."""

    trace: str
    policy: str
    mode: str
    max_procs: int
    submit: np.ndarray
    runtime: np.ndarray
    request: np.ndarray
    procs: np.ndarray
    limit: np.ndarray
    overran: np.ndarray
    first_start: np.ndarray
    final_start: np.ndarray
    final_end: np.ndarray
    wasted: float
    killed_work: np.ndarray | None = None
    advised: np.ndarray | None = None

    def metrics(self, tau: float = 10.0, mask: np.ndarray | None = None) -> dict:
        """Scheduling metrics, optionally over a subset of jobs (``mask``).

        ``tau`` is the bounded-slowdown threshold in seconds. Utilization is
        always computed over the whole machine.
        """
        m = np.ones(self.submit.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        response = (self.final_end - self.submit)[m]
        runtime = self.runtime[m]
        procs = self.procs[m]
        wait = response - runtime
        bsld = np.maximum(1.0, response / np.maximum(runtime, tau))
        work = float((procs * runtime).sum())
        killed_work = float(self.killed_work[m].sum()) if self.killed_work is not None else self.wasted
        total_work = float((self.procs * self.runtime).sum())
        span = float(self.final_end.max() - self.submit.min())
        return {
            "trace": self.trace,
            "policy": self.policy,
            "mode": self.mode,
            "jobs": int(m.sum()),
            "kill_rate": float(self.overran[m].mean()) if self.mode == "enforce" else 0.0,
            "overrun_rate": float(self.overran[m].mean()),
            "mean_wait_h": float(wait.mean() / 3600.0),
            "median_wait_h": float(np.median(wait) / 3600.0),
            "mean_bsld": float(bsld.mean()),
            "p95_bsld": float(np.quantile(bsld, 0.95)),
            "wasted_frac": killed_work / work if work > 0 else 0.0,
            "utilization": (total_work + self.wasted) / (self.max_procs * span) if span > 0 else float("nan"),
            "reserved_vs_request": float((procs * self.limit[m]).sum() / (procs * self.request[m]).sum()),
        }


def simulate(
    trace: Trace,
    policy: Policy,
    *,
    mode: str = "enforce",
    max_procs: int | None = None,
    backfill: bool = True,
    bf_depth: int | None = None,
    requeue: str = "tail",
) -> SimResult:
    """Simulate FCFS + EASY backfilling with limits chosen by ``policy``.

    ``bf_depth`` caps how many queued jobs one backfilling pass examines
    (``None`` examines the whole queue). ``requeue`` places killed jobs at the
    end of the queue (``"tail"``) or back at their original position
    (``"original"``).
    """
    if mode not in {"enforce", "advisory"}:
        raise ValueError("mode must be 'enforce' or 'advisory'")
    if requeue not in {"tail", "original"}:
        raise ValueError("requeue must be 'tail' or 'original'")
    n = len(trace)
    P = int(max_procs or trace.max_procs)
    users, n_users = trace.user_codes()
    submit = trace.array("submit")
    submit_list = submit.tolist()
    runtime = trace.array("runtime").tolist()
    request = trace.array("request").tolist()
    procs = trace.array("procs", np.int64).tolist()
    if max(procs) > P:
        raise ValueError("a job asks for more processors than the machine has")
    policy.reset(trace, users, n_users)
    enforce = mode == "enforce"
    depth = n if bf_depth is None else int(bf_depth)

    limit = np.full(n, np.nan)
    overran = np.zeros(n, dtype=bool)
    first_start = np.full(n, np.nan)
    final_start = np.full(n, np.nan)
    final_end = np.full(n, np.nan)
    killed_work = np.zeros(n)
    wasted = 0.0

    events: list[tuple[float, int, int, int]] = [(float(submit[j]), _ARRIVE, j, j) for j in range(n)]
    heapq.heapify(events)
    seq = n
    queue: list[list] = []  # [job, estimate, attempt]
    running: dict[int, list] = {}  # job -> [start, estimated end, procs, attempt]
    free = P

    def start_job(entry: list, now: float) -> None:
        nonlocal free, seq
        j, est, attempt = entry
        p = procs[j]
        running[j] = [now, now + est, p, attempt]
        free -= p
        if attempt == 0:
            first_start[j] = now
        final_start[j] = now
        r = runtime[j]
        if attempt == 0 and exceeds(r, est):
            overran[j] = True
            if enforce:
                heapq.heappush(events, (now + est, _KILL, seq, j))
            else:
                heapq.heappush(events, (now + est, _CROSS, seq, j))
                heapq.heappush(events, (now + r, _END, seq + 1, j))
                seq += 1
        else:
            heapq.heappush(events, (now + r, _END, seq, j))
        seq += 1

    def schedule(now: float, full_pass: bool, new_from: int) -> None:
        nonlocal free
        popped = 0
        while queue and procs[queue[0][0]] <= free:
            start_job(queue.pop(0), now)
            popped += 1
        if not backfill or len(queue) < 2 or free <= 0:
            return
        if popped:  # a new head means a new reservation: re-examine every queued job
            full_pass = True
        head_p = procs[queue[0][0]]
        ends = sorted((e if e > now else now, p) for _, e, p, _ in running.values())
        avail = free
        shadow, extra = math.inf, 0
        for e, p in ends:
            avail += p
            if avail >= head_p:
                shadow, extra = e, avail - head_p
                break
        # Without a change in running jobs or in the head, only newly queued jobs can backfill.
        i = 1 if full_pass else max(1, new_from - popped)
        scanned = 0
        while i < len(queue) and free > 0 and scanned < depth:
            j, est, _ = queue[i]
            p = procs[j]
            scanned += 1
            if p <= free:
                if now + est <= shadow:
                    start_job(queue.pop(i), now)
                    continue
                if p <= extra:
                    extra -= p
                    start_job(queue.pop(i), now)
                    continue
            i += 1

    while events:
        now = events[0][0]
        full_pass = False
        new_from = len(queue)
        while events and events[0][0] == now:
            _, kind, _, j = heapq.heappop(events)
            if kind == _ARRIVE:
                L = float(policy.limit(j, now))
                if not 0 < L <= request[j] * (1 + 1e-9):
                    raise ValueError(f"policy {policy.name!r} returned limit {L} for job {j} (request {request[j]})")
                limit[j] = L
                queue.append([j, L, 0])
            elif kind == _END:
                st, _, p, attempt = running.pop(j)
                free += p
                final_end[j] = now
                policy.on_finish(j, now, runtime[j], attempt == 0)
                full_pass = True
            elif kind == _KILL:
                st, _, p, _ = running.pop(j)
                free += p
                lost = p * (now - st)
                wasted += lost
                killed_work[j] += lost
                policy.on_kill(j, now)
                entry = [j, request[j], 1]
                if requeue == "tail":
                    queue.append(entry)
                else:
                    queue.insert(bisect.bisect_right(queue, submit_list[j], key=lambda e: submit_list[e[0]]), entry)
                full_pass = True
            else:  # _CROSS: the job keeps running; assume it now runs until its request
                entry = running.get(j)
                if entry is not None:
                    entry[1] = entry[0] + request[j]
                    policy.on_cross(j, now)
                    full_pass = True
        schedule(now, full_pass, new_from)

    if np.isnan(final_end).any():
        raise RuntimeError("simulation ended with unfinished jobs")
    return SimResult(
        trace=trace.name,
        policy=policy.name,
        mode=mode,
        max_procs=P,
        submit=submit,
        runtime=np.asarray(runtime),
        request=np.asarray(request),
        procs=np.asarray(procs, dtype=float),
        limit=limit,
        overran=overran,
        first_start=first_start,
        final_start=final_start,
        final_end=final_end,
        wasted=wasted,
        killed_work=killed_work,
        advised=getattr(policy, "advised", None),
    )
