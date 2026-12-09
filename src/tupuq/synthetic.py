"""A synthetic workload with known structure, for tests and demonstrations.

Each user has a log-normal runtime distribution and a habitual over-request
factor; requests are rounded up to common limits (5 min ... 48 h). Jobs that
outlive their request are cut at it. Optionally, a fraction of users change
their runtimes part-way through the trace while keeping their old request
habits, which creates the kind of drift seen in production logs. Wait times
come from simulating the trace with FCFS + EASY backfilling, so the result is
a self-consistent trace that every part of Tupuq can replay.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .trace import Trace

__all__ = ["synthetic_trace"]

_GRID = np.array([5, 10, 15, 30, 60, 120, 240, 480, 720, 1080, 1440, 2880], dtype=float) * 60.0


def synthetic_trace(
    n_jobs: int = 20000,
    *,
    n_users: int = 80,
    max_procs: int = 128,
    load: float = 0.75,
    drift_at: float | None = None,
    drift_users: float = 0.3,
    drift_shift: float = 1.0,
    seed: int = 0,
    schedule: bool = True,
) -> Trace:
    """Generate a synthetic trace.

    Parameters
    ----------
    n_jobs, n_users, max_procs:
        Size of the workload and of the machine.
    load:
        Offered load (processor-seconds demanded / available) used to set the
        arrival rate.
    drift_at:
        Fraction of the trace after which drifting users change behaviour
        (``None`` disables drift).
    drift_users, drift_shift:
        Share of users that drift and the size of their shift in log runtime
        (up or down at random).
    schedule:
        If true, wait times come from an FCFS + EASY simulation with the
        requests as estimates; otherwise they are zero.
    """
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, n_users + 1) ** 1.1
    weights /= weights.sum()
    mu = rng.normal(np.log(1800.0), 1.2, n_users)
    sigma = rng.uniform(0.3, 1.2, n_users)
    over = np.exp(rng.normal(np.log(4.0), 0.7, n_users))
    width = rng.integers(0, max(1, int(np.log2(max_procs)) - 1), n_users)

    user = rng.choice(n_users, size=n_jobs, p=weights)
    shift = np.zeros(n_jobs)
    if drift_at is not None:
        drifted = rng.random(n_users) < drift_users
        sign = rng.choice([-1.0, 1.0], n_users)
        after = np.arange(n_jobs) >= int(drift_at * n_jobs)
        shift = np.where(after & drifted[user], sign[user] * drift_shift, 0.0)
    runtime = np.maximum(np.exp(rng.normal(mu[user] + shift, sigma[user])), 10.0)

    typical = np.exp(mu + sigma) * over
    base = np.minimum(np.searchsorted(_GRID, typical), _GRID.size - 1)
    idx = np.clip(base[user] + rng.choice([-1, 0, 0, 0, 1], n_jobs), 0, _GRID.size - 1)
    request = _GRID[idx]
    runtime = np.round(np.minimum(runtime, request))
    exponent = np.maximum(width[user] + rng.integers(-1, 2, n_jobs), 0)
    procs = np.minimum(2**exponent, max_procs).astype(np.int64)

    span = float((procs * runtime).sum()) / (load * max_procs)
    gaps = rng.exponential(1.0, n_jobs)
    submit = np.round(np.cumsum(gaps) / gaps.sum() * span)

    jobs = pd.DataFrame(
        {
            "job_id": np.arange(1, n_jobs + 1, dtype=np.int64),
            "submit": submit,
            "wait": 0.0,
            "runtime": runtime,
            "request": request,
            "procs": procs,
            "user": user.astype(np.int64),
            "queue": 0,
            "status": 1,
        }
    )
    meta = {
        "synthetic": {
            "n_jobs": n_jobs,
            "n_users": n_users,
            "load": load,
            "drift_at": drift_at,
            "drift_users": drift_users,
            "drift_shift": drift_shift,
            "seed": seed,
        }
    }
    trace = Trace(jobs, name="synthetic", max_procs=max_procs, meta=meta)
    if schedule:
        from .simulator import RequestPolicy, simulate

        res = simulate(trace, RequestPolicy(), mode="advisory")
        jobs = trace.jobs.copy()
        jobs["wait"] = res.final_start - res.submit
        trace = Trace(jobs, name="synthetic", max_procs=max_procs, meta=meta)
    return trace
