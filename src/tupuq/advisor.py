"""Recommend a walltime limit for a new job from a site's job history.

:func:`recommend` replays the history in event time (so the predictor and the
calibrator are in exactly the state a live deployment would have reached),
then advises the new submission. It is what ``tupuq recommend`` runs.
"""

from __future__ import annotations

import math

import numpy as np

from .calibrators import INF, make_calibrator
from .predictors import make_predictor
from .replay import limit_from_q, predict_online, replay
from .trace import Trace

__all__ = ["recommend", "format_slurm_time"]


def format_slurm_time(seconds: float) -> str:
    """Format seconds as a Slurm ``--time`` value (``[D-]HH:MM:SS``), rounding up to minutes."""
    total = int(math.ceil(seconds / 60.0)) * 60
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    hms = f"{hours:02d}:{minutes:02d}:00"
    return f"{days}-{hms}" if days else hms


def recommend(
    history: Trace,
    *,
    user,
    request: float,
    procs: int,
    queue: int = -1,
    alpha: float = 0.05,
    predictor: str = "last2",
    calibrator: str = "user-tracker",
    min_limit: float = 60.0,
    calibrator_kwargs: dict | None = None,
    predictor_kwargs: dict | None = None,
) -> dict:
    """Advise a limit for a job of ``user`` asking for ``request`` seconds on ``procs`` processors.

    Returns a dictionary with the predicted runtime, the calibrator offset,
    the recommended limit (seconds and Slurm format) and the kill rate the
    same advisor would have had over the history.
    """
    if request <= 0 or procs <= 0:
        raise ValueError("request and procs must be positive")
    pred = make_predictor(predictor, **(predictor_kwargs or {}))
    yhat, state = predict_online(history, pred, min_limit=min_limit, return_state=True)
    cal = make_calibrator(calibrator, alpha, **(calibrator_kwargs or {}))
    res = replay(history, yhat, {calibrator: cal}, min_limit=min_limit, drain=True)

    n_users = len(state.user_codes)
    code = state.user_codes.get(user, n_users)  # unseen users use the spare slot
    t = state.t_last
    hist = state.hist
    pred.maybe_update(math.inf)  # refit on every finished job, if the model is trainable
    f = hist.features(code, t, math.log(request), math.log(procs), queue) if pred.needs_features else None
    y = min(request, max(min_limit, pred.predict(len(history), t, hist, code, request, f)))
    q = cal.decide(len(history), code)
    limit = limit_from_q(y, request, q, min_limit)
    limit = min(request, math.ceil(limit / 60.0) * 60.0)

    known = code < n_users
    user_jobs = int((res.users == code).sum()) if known else 0
    user_kill = float(res.errors[calibrator][res.users == code].mean()) if user_jobs else float("nan")
    return {
        "user": user,
        "known_user": bool(known),
        "user_jobs_in_history": user_jobs,
        "request_s": float(request),
        "predicted_runtime_s": float(y),
        "offset_q": float(q) if q != INF else float("inf"),
        "limit_s": float(limit),
        "slurm_time": format_slurm_time(limit),
        "alpha": alpha,
        "history_kill_rate": float(res.kill_rate(calibrator)),
        "history_user_kill_rate": user_kill,
        "reserved_vs_request_history": float(np.sum(res.procs * res.limits[calibrator]) / np.sum(res.procs * res.request)),
    }
