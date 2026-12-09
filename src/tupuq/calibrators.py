"""Online calibrators that turn a runtime prediction into a walltime limit.

For a job with prediction ``yhat`` and request ``req`` a calibrator supplies a
log-scale offset ``q`` and the limit is

    L = min(req, max(min_limit, yhat * exp(q)))          (q = +inf gives L = req)

The job is *killed* (an error, ``err = 1``) when its runtime exceeds ``L``.
With the effective score ``s = log(min(runtime, req) / yhat)`` the error is
exactly ``s > q``, so every calibrator below is a rule for choosing ``q`` so
that the fraction of killed jobs stays near a target ``alpha``.

Calibrators see outcomes only when a replay or simulation delivers them
(:meth:`Calibrator.update`), which is what makes feedback delays matter:

``feedback = "completion"``
    the score is delivered when the job ends;
``feedback = "early"``
    only the error is needed, so it is delivered as soon as it is known: when
    the job ends or when it crosses its limit, whichever comes first;
``feedback = "oracle"``
    the score is delivered at submission. This is impossible in practice and
    exists only to measure how optimistic leaky evaluations are.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

__all__ = [
    "INF",
    "conformal_quantile",
    "Calibrator",
    "NoCalibration",
    "FixedFactor",
    "StaticConformal",
    "RollingConformal",
    "OracleRollingConformal",
    "DelayedACI",
    "QuantileTracker",
    "GroupQuantileTracker",
    "make_calibrator",
]

INF = math.inf


def conformal_quantile(scores, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score.

    Returns +inf when there are too few scores for the requested level and
    -inf when ``alpha >= 1``.
    """
    s = np.asarray(scores, dtype=float)
    n = s.size
    if alpha >= 1.0:
        return -INF
    if n == 0 or alpha <= 0.0:
        return INF
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return INF
    return float(np.partition(s, k - 1)[k - 1])


class Calibrator:
    """Base class.

    The replay calls :meth:`decide` once per job at submission and
    :meth:`update` once per job when its outcome arrives. Subclasses implement
    :meth:`_threshold` and :meth:`_update`.
    """

    name = "calibrator"
    #: False for diagnostics that use information unavailable in practice.
    deployable = True
    #: When outcomes are delivered: "completion", "early" or "oracle".
    feedback = "completion"

    def __init__(self, alpha: float | None = None) -> None:
        if alpha is not None and not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        """Forget all state (called before every replay)."""
        self._pending: dict[int, tuple[int, float, str]] = {}

    def decide(self, j: int, group: int) -> float:
        """Return the log offset ``q`` for job ``j`` of ``group`` and remember it."""
        q, tag = self._threshold(group)
        self._pending[j] = (group, q, tag)
        return q

    def update(self, j: int, score: float, err: bool) -> None:
        """Deliver the outcome of job ``j``: its (possibly censored) score and error."""
        group, q_used, tag = self._pending.pop(j)
        self._update(score, bool(err), group, q_used, tag)

    def _threshold(self, group: int) -> tuple[float, str]:
        raise NotImplementedError

    def _update(self, score: float, err: bool, group: int, q_used: float, tag: str) -> None:
        raise NotImplementedError

    def state(self) -> dict:
        """A small summary of the current state, for reports."""
        return {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(alpha={self.alpha})"


class NoCalibration(Calibrator):
    """Use the prediction itself as the limit (q = 0)."""

    name = "uncalibrated"

    def __init__(self) -> None:
        super().__init__(None)

    def _threshold(self, group):
        return 0.0, "fixed"

    def _update(self, score, err, group, q_used, tag):
        pass


class FixedFactor(Calibrator):
    """A fixed safety factor: L = factor * yhat (q = log factor)."""

    def __init__(self, factor: float = 2.0) -> None:
        if factor <= 0:
            raise ValueError("factor must be positive")
        self.factor = float(factor)
        self.name = f"x{factor:g}"
        super().__init__(None)

    def _threshold(self, group):
        return math.log(self.factor), "fixed"

    def _update(self, score, err, group, q_used, tag):
        pass

    def __repr__(self) -> str:
        return f"FixedFactor({self.factor:g})"


class StaticConformal(Calibrator):
    """Split conformal calibration fitted once on the first ``n_cal`` outcomes.

    Limits equal requests until ``n_cal`` scores have arrived; the conformal
    quantile is then frozen. This mirrors buffers fitted once on a training
    split, and is valid only while the workload stays exchangeable.
    """

    name = "static"

    def __init__(self, alpha: float, n_cal: int = 2000) -> None:
        self.n_cal = int(n_cal)
        super().__init__(alpha)

    def reset(self):
        super().reset()
        self._scores: list[float] = []
        self._q = INF

    def _threshold(self, group):
        return self._q, ("active" if self._q < INF else "warm")

    def _update(self, score, err, group, q_used, tag):
        if len(self._scores) < self.n_cal:
            self._scores.append(score)
            if len(self._scores) == self.n_cal:
                self._q = conformal_quantile(self._scores, self.alpha)

    def state(self):
        return {"q": self._q, "n_cal": len(self._scores)}


class RollingConformal(Calibrator):
    """Conformal quantile of the last ``window`` scores that have *arrived*.

    Deployable, but the arrived scores over-represent short jobs: long jobs
    submitted recently have not finished yet (outcome-dependent delay).
    """

    name = "rolling"

    def __init__(self, alpha: float, window: int = 2000, min_obs: int = 200) -> None:
        self.window = int(window)
        self.min_obs = int(min_obs)
        super().__init__(alpha)

    def reset(self):
        super().reset()
        self._scores: deque[float] = deque(maxlen=self.window)
        self._cache = INF
        self._dirty = False

    def _threshold(self, group):
        if len(self._scores) < self.min_obs:
            return INF, "warm"
        if self._dirty:
            self._cache = conformal_quantile(self._scores, self.alpha)
            self._dirty = False
        return self._cache, "active"

    def _update(self, score, err, group, q_used, tag):
        self._scores.append(score)
        self._dirty = True


class OracleRollingConformal(RollingConformal):
    """Rolling conformal with scores revealed at submission (a leaky diagnostic).

    No scheduler can run this: it uses runtimes of jobs that have not finished.
    It shows how much a leaky replay flatters a calibrator.
    """

    name = "rolling-oracle"
    deployable = False
    feedback = "oracle"


class DelayedACI(Calibrator):
    """Adaptive conformal inference (Gibbs and Candes, 2021) with delayed feedback.

    The working level ``alpha_t`` moves by ``gamma * (alpha - err)`` each time
    an outcome arrives, and ``q`` is the conformal quantile at level
    ``alpha_t`` of the last ``window`` arrived scores.
    """

    name = "aci"

    def __init__(self, alpha: float, gamma: float = 0.005, window: int = 2000, min_obs: int = 200) -> None:
        self.gamma = float(gamma)
        self.window = int(window)
        self.min_obs = int(min_obs)
        super().__init__(alpha)

    def reset(self):
        super().reset()
        self._scores: deque[float] = deque(maxlen=self.window)
        self.alpha_t = self.alpha

    def _threshold(self, group):
        if len(self._scores) < self.min_obs:
            return INF, "warm"
        if self.alpha_t <= 0.0:
            return INF, "active"
        if self.alpha_t >= 1.0:
            return -INF, "active"
        return conformal_quantile(self._scores, self.alpha_t), "active"

    def _update(self, score, err, group, q_used, tag):
        self._scores.append(score)
        if tag == "active":
            self.alpha_t += self.gamma * (self.alpha - err)

    def state(self):
        return {"alpha_t": self.alpha_t}


class QuantileTracker(Calibrator):
    """Online quantile tracking with error-only, delayed feedback.

    ``q <- q + eta * (err - alpha)`` whenever an outcome arrives (the P-control
    step of Angelopoulos, Candes and Tibshirani, 2023). Only the error is
    needed, so a job's outcome counts as soon as it ends or crosses its limit,
    and a killed job's unknown runtime does not matter.

    Warm start: limits equal requests until ``warmup`` scores have arrived
    (every job finishes then, so the scores are exact); ``q`` then starts at
    their conformal quantile.

    Guarantee (Proposition 1 of the paper): if every score is at most B and
    at most K decisions await feedback at any time, the T tracked decisions
    satisfy ``mean(err) <= alpha + max(B - q1, 0) / (eta T) + (1 - alpha)(K + 1) / T``,
    where q1 is the offset after the warm start, for any sequence of scores
    and any delays. If scores are also at least -B and limits are not raised
    to a floor, ``mean(err) >= alpha - max(q1 + B, 0) / (eta T) - alpha (K + 1) / T``.
    ``bounds`` optionally clips the offset; leave it as ``None`` (the default)
    for the guarantee to hold.
    """

    name = "tracker"
    feedback = "early"

    def __init__(
        self,
        alpha: float,
        eta: float = 0.05,
        warmup: int = 500,
        q0: float | None = None,
        bounds: tuple[float, float] | None = None,
    ) -> None:
        if eta <= 0:
            raise ValueError("eta must be positive")
        self.eta = float(eta)
        self.warmup = int(warmup)
        self.q0 = q0
        self.bounds = bounds
        super().__init__(alpha)

    def reset(self):
        super().reset()
        self.q = INF if self.q0 is None else float(self.q0)
        self._warm: list[float] = []

    def _clip(self, q: float) -> float:
        if self.bounds is None:
            return q
        lo, hi = self.bounds
        return min(max(q, lo), hi)

    def _step(self, q: float, err: bool) -> float:
        return self._clip(q + self.eta * (float(err) - self.alpha))

    def _threshold(self, group):
        return self.q, ("warm" if self.q == INF else "active")

    def _update(self, score, err, group, q_used, tag):
        if self.q == INF:
            self._warm.append(score)
            if len(self._warm) >= self.warmup:
                self.q = self._clip(conformal_quantile(self._warm, self.alpha))
            return
        if tag == "active":
            self.q = self._step(self.q, err)

    def state(self):
        return {"q": self.q}


class GroupQuantileTracker(QuantileTracker):
    """One quantile tracker per group (by default, per user).

    A global tracker serves users with fewer than ``min_obs`` outcomes. When a
    user reaches ``min_obs`` outcomes, the user's own tracker starts from the
    current global ``q`` and is updated only by that user's later outcomes, so
    Proposition 1 applies to each user separately.
    """

    name = "user-tracker"

    def __init__(
        self,
        alpha: float,
        eta: float = 0.05,
        warmup: int = 500,
        min_obs: int = 20,
        eta_group: float | None = None,
        **kwargs,
    ) -> None:
        self.min_obs = int(min_obs)
        self.eta_group = float(eta_group) if eta_group is not None else float(eta)
        super().__init__(alpha, eta=eta, warmup=warmup, **kwargs)

    def reset(self):
        super().reset()
        self.group_q: dict[int, float] = {}
        self.group_n: dict[int, int] = {}

    def _threshold(self, group):
        if self.q == INF:
            return INF, "warm"
        if group in self.group_q:
            return self.group_q[group], "group"
        return self.q, "active"

    def _update(self, score, err, group, q_used, tag):
        if self.q == INF:
            super()._update(score, err, group, q_used, tag)
            return
        n = self.group_n.get(group, 0) + 1
        self.group_n[group] = n
        if tag == "group":
            self.group_q[group] = self._clip(self.group_q[group] + self.eta_group * (float(err) - self.alpha))
        elif tag == "active":
            self.q = self._step(self.q, err)
        if n >= self.min_obs and group not in self.group_q:
            self.group_q[group] = self.q

    def state(self):
        return {"q": self.q, "groups": len(self.group_q)}


def make_calibrator(name: str, alpha: float, **kwargs) -> Calibrator:
    """Build a calibrator from its short name."""
    key = name.lower().replace("_", "-")
    table = {
        "static": StaticConformal,
        "rolling": RollingConformal,
        "rolling-oracle": OracleRollingConformal,
        "oracle": OracleRollingConformal,
        "aci": DelayedACI,
        "tracker": QuantileTracker,
        "user-tracker": GroupQuantileTracker,
    }
    if key in table:
        return table[key](alpha, **kwargs)
    if key in {"none", "uncalibrated"}:
        return NoCalibration()
    if key.startswith("x"):
        return FixedFactor(float(key[1:]))
    raise ValueError(f"unknown calibrator {name!r}; choose one of {', '.join(sorted(table))}, none or x<factor>")
