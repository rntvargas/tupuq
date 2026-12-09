"""Feedback-aware job history and submission-time features.

:class:`History` holds what a scheduler knows about each user's *finished*
jobs at the current replay time. A job enters the history only when its
outcome is observed (:meth:`History.on_finish`), never at submission, so
features computed from it cannot leak runtimes that are still unknown.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

__all__ = ["History", "FEATURE_NAMES"]

#: Columns of the feature matrix produced by :meth:`History.features`.
FEATURE_NAMES = (
    "log_request",
    "log_procs",
    "user_last_log_runtime",
    "user_last2_log_runtime",
    "user_median_log_ratio",
    "user_log_n_finished",
    "user_jobs_in_flight",
    "hour_sin",
    "hour_cos",
    "weekday",
    "user_log_gap",
    "queue",
    "global_median_log_ratio",
)

_NAN = float("nan")


class History:
    """Per-user record of finished jobs, as known at the current time.

    Parameters
    ----------
    n_users:
        Number of distinct users (user codes run from 0 to ``n_users - 1``).
    k_last:
        Number of most recent runtimes kept per user (Tsafrir's Last-2 uses 2).
    m_ratio:
        Number of recent ``log(runtime / request)`` values kept per user.
    global_window:
        Number of recent ratios kept across all users (a drift signal).
    epoch_offset:
        Seconds added to replay time to obtain local wall-clock time.
    """

    def __init__(
        self,
        n_users: int,
        *,
        k_last: int = 2,
        m_ratio: int = 20,
        global_window: int = 1000,
        epoch_offset: float = 0.0,
    ) -> None:
        self.n_users = int(n_users)
        self.epoch_offset = float(epoch_offset)
        self._last = [deque(maxlen=k_last) for _ in range(self.n_users)]
        self._ratio = [deque(maxlen=m_ratio) for _ in range(self.n_users)]
        self._ratio_median = np.full(self.n_users, np.nan)
        self.n_finished = np.zeros(self.n_users, dtype=np.int64)
        self.in_flight = np.zeros(self.n_users, dtype=np.int64)
        self.last_submit = np.full(self.n_users, np.nan)
        self._global = deque(maxlen=global_window)
        self._global_median = _NAN
        self._global_dirty = False

    # ------------------------------------------------------------------ events
    def on_submit(self, user: int, t: float) -> None:
        """Record a submission (call *after* computing the job's features)."""
        self.in_flight[user] += 1
        self.last_submit[user] = t

    def on_finish(self, user: int, log_runtime: float, log_ratio: float) -> None:
        """Record that a job of ``user`` finished with the given log runtime."""
        if self.in_flight[user] > 0:
            self.in_flight[user] -= 1
        self.n_finished[user] += 1
        self._last[user].append(log_runtime)
        ratios = self._ratio[user]
        ratios.append(log_ratio)
        self._ratio_median[user] = float(np.median(ratios)) if len(ratios) > 1 else ratios[0]
        self._global.append(log_ratio)
        self._global_dirty = True

    def on_outcome_unknown(self, user: int) -> None:
        """A job left the system without revealing its runtime (e.g. killed)."""
        if self.in_flight[user] > 0:
            self.in_flight[user] -= 1

    # ----------------------------------------------------------------- queries
    def last_log_runtimes(self, user: int) -> tuple[float, ...]:
        return tuple(self._last[user])

    def lastk_log_mean(self, user: int) -> float:
        """Mean of the user's last k log runtimes (NaN without history)."""
        last = self._last[user]
        return sum(last) / len(last) if last else _NAN

    def lastk_mean_runtime(self, user: int) -> float:
        """Arithmetic mean of the user's last k runtimes, in seconds (NaN without history)."""
        last = self._last[user]
        return sum(math.exp(v) for v in last) / len(last) if last else _NAN

    def user_median_log_ratio(self, user: int) -> float:
        return float(self._ratio_median[user])

    def global_median_log_ratio(self) -> float:
        if self._global_dirty:
            self._global_median = float(np.median(self._global)) if self._global else _NAN
            self._global_dirty = False
        return self._global_median

    def features(self, user: int, t: float, log_request: float, log_procs: float, queue: float) -> np.ndarray:
        """Submission-time feature vector (see :data:`FEATURE_NAMES`)."""
        last = self._last[user]
        last1 = last[-1] if last else _NAN
        last2 = (last[-1] + last[-2]) / 2.0 if len(last) >= 2 else last1
        local = t + self.epoch_offset
        hour = (local % 86400.0) / 3600.0
        weekday = float((int(local // 86400.0) + 3) % 7)  # 0 = Monday
        gap = t - self.last_submit[user]
        return np.array(
            [
                log_request,
                log_procs,
                last1,
                last2,
                self._ratio_median[user],
                math.log1p(self.n_finished[user]),
                float(self.in_flight[user]),
                math.sin(2.0 * math.pi * hour / 24.0),
                math.cos(2.0 * math.pi * hour / 24.0),
                weekday,
                math.log1p(gap) if gap == gap and gap >= 0 else _NAN,
                float(queue),
                self.global_median_log_ratio(),
            ],
            dtype=float,
        )
