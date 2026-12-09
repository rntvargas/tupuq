"""Runtime predictors that use only information available at submission time.

Every predictor returns a point estimate ``yhat`` (seconds) of a job's runtime.
Calibrators (:mod:`tupuq.calibrators`) then turn ``yhat`` into a walltime
limit. Predictors read the :class:`~tupuq.history.History` of *finished* jobs
and are told about new outcomes through :meth:`Predictor.on_finish`.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .history import FEATURE_NAMES, History

__all__ = [
    "Predictor",
    "RequestPredictor",
    "LastKPredictor",
    "UserRatioPredictor",
    "GBMPredictor",
    "make_predictor",
]


class Predictor:
    """Base class. Subclasses override :meth:`predict`."""

    name = "predictor"
    #: Whether :meth:`predict` needs the feature vector of the job.
    needs_features = False
    #: Number of past runtimes per user the predictor reads from the history.
    k_last = 2

    def reset(self, n_jobs: int, n_users: int) -> None:
        """Prepare for a new replay of ``n_jobs`` jobs."""

    def predict(self, j: int, t: float, hist: History, user: int, request: float, features: np.ndarray | None) -> float:
        raise NotImplementedError

    def on_finish(self, j: int, t: float, log_runtime: float) -> None:
        """Job ``j`` finished at time ``t``; its runtime is now known."""

    def maybe_update(self, t: float, out: np.ndarray | None = None) -> None:
        """Called before each decision; models retrain here when due."""

    def flush(self, out: np.ndarray) -> None:
        """Write any predictions deferred in batch mode into ``out``."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class RequestPredictor(Predictor):
    """The user's own request (the status quo)."""

    name = "request"

    def predict(self, j, t, hist, user, request, features):
        return request


class LastKPredictor(Predictor):
    """Mean of the user's last ``k`` runtimes (Tsafrir, Etsion and Feitelson, 2007).

    Falls back to the request for users without finished jobs.
    """

    name = "last2"

    def __init__(self, k: int = 2) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k_last = int(k)
        self.name = f"last{k}"

    def predict(self, j, t, hist, user, request, features):
        mean = hist.lastk_mean_runtime(user)
        return request if math.isnan(mean) else min(mean, request)

    def __repr__(self) -> str:
        return f"LastKPredictor(k={self.k_last})"


class UserRatioPredictor(Predictor):
    """Request scaled by the user's median ``runtime / request`` ratio.

    Captures habitual over-requesting. Users without history get the median
    ratio of recently finished jobs across all users.
    """

    name = "user-ratio"

    def predict(self, j, t, hist, user, request, features):
        ratio = hist.user_median_log_ratio(user)
        if math.isnan(ratio):
            ratio = hist.global_median_log_ratio()
        if math.isnan(ratio):
            return request
        return request * math.exp(min(ratio, 0.0))


class _FastForest:
    """Single-row evaluator for a fitted ``HistGradientBoostingRegressor``.

    scikit-learn's ``predict`` costs milliseconds per call because it is built
    for batches; the closed-loop simulator predicts one job at a time. This
    class walks the fitted trees in plain Python. It reads private attributes,
    so it is verified against ``model.predict`` after every fit and disabled
    on any mismatch (``GBMPredictor`` then falls back to ``model.predict``).
    """

    def __init__(self, model) -> None:
        self.base = float(np.ravel(model._baseline_prediction)[0])
        feat, thr, mleft, left, right, leaf, value, roots = [], [], [], [], [], [], [], []
        offset = 0
        for per_iteration in model._predictors:
            nodes = per_iteration[0].nodes
            if np.any(nodes["is_categorical"]):
                raise ValueError("categorical splits are not supported")
            roots.append(offset)
            feat += nodes["feature_idx"].tolist()
            thr += nodes["num_threshold"].tolist()
            mleft += nodes["missing_go_to_left"].astype(bool).tolist()
            left += (nodes["left"].astype(np.int64) + offset).tolist()
            right += (nodes["right"].astype(np.int64) + offset).tolist()
            leaf += nodes["is_leaf"].astype(bool).tolist()
            value += nodes["value"].tolist()
            offset += len(nodes)
        self.feat, self.thr, self.mleft = feat, thr, mleft
        self.left, self.right, self.leaf, self.value, self.roots = left, right, leaf, value, roots

    def predict_one(self, x: np.ndarray) -> float:
        xs = x.tolist()
        feat, thr, mleft, left, right, leaf, value = self.feat, self.thr, self.mleft, self.left, self.right, self.leaf, self.value
        total = self.base
        for node in self.roots:
            while not leaf[node]:
                v = xs[feat[node]]
                if v != v:  # NaN
                    node = left[node] if mleft[node] else right[node]
                elif v <= thr[node]:
                    node = left[node]
                else:
                    node = right[node]
            total += value[node]
        return total

    @classmethod
    def verified(cls, model, X: np.ndarray) -> "_FastForest | None":
        try:
            fast = cls(model)
            rows = X[: min(len(X), 64)]
            ref = model.predict(rows)
            got = np.array([fast.predict_one(r) for r in rows])
            return fast if np.allclose(got, ref, rtol=0.0, atol=1e-9) else None
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return None


class GBMPredictor(Predictor):
    """Gradient-boosted trees on submission-time features, retrained online.

    The model (scikit-learn ``HistGradientBoostingRegressor`` on log runtime)
    is refitted every ``retrain_every`` seconds of trace time on the last
    ``window`` jobs that had *finished* by then, using the features those jobs
    had at their own submission. Until ``min_train`` jobs have finished, the
    ``fallback`` predictor is used.
    """

    name = "gbm"
    needs_features = True

    def __init__(
        self,
        *,
        retrain_every: float = 14 * 86400.0,
        window: int = 20000,
        min_train: int = 500,
        max_iter: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int = 31,
        l2_regularization: float = 1.0,
        random_state: int = 0,
        fallback: Predictor | None = None,
    ) -> None:
        self.retrain_every = float(retrain_every)
        self.window = int(window)
        self.min_train = int(min_train)
        self.params = dict(
            loss="squared_error",
            max_iter=int(max_iter),
            learning_rate=float(learning_rate),
            max_leaf_nodes=int(max_leaf_nodes),
            l2_regularization=float(l2_regularization),
            early_stopping=False,
            random_state=random_state,
        )
        self.fallback = fallback if fallback is not None else UserRatioPredictor()
        self.batch_mode = False
        self.reset(0, 0)

    def reset(self, n_jobs: int, n_users: int) -> None:
        self.fallback.reset(n_jobs, n_users)
        self._F = np.full((max(n_jobs, 1), len(FEATURE_NAMES)), np.nan)
        self._y = np.full(max(n_jobs, 1), np.nan)
        self._finished: deque[int] = deque(maxlen=self.window)
        self._pending: list[int] = []
        self.model = None
        self._fast = None
        self._next_fit = math.inf
        self.n_fits = 0
        self.fit_times: list[float] = []

    def _ensure_capacity(self, j: int) -> None:
        if j >= self._F.shape[0]:
            grow = max(j + 1, 2 * self._F.shape[0])
            F = np.full((grow, self._F.shape[1]), np.nan)
            F[: self._F.shape[0]] = self._F
            y = np.full(grow, np.nan)
            y[: self._y.shape[0]] = self._y
            self._F, self._y = F, y

    def predict(self, j, t, hist, user, request, features):
        self._ensure_capacity(j)
        self._F[j] = features
        if self.model is None:
            return self.fallback.predict(j, t, hist, user, request, features)
        if self.batch_mode:
            self._pending.append(j)
            return math.nan
        if self._fast is not None:
            return math.exp(self._fast.predict_one(features))
        return float(np.exp(self.model.predict(features[None, :])[0]))

    def on_finish(self, j, t, log_runtime):
        self._ensure_capacity(j)
        self._y[j] = log_runtime
        self._finished.append(j)
        self.fallback.on_finish(j, t, log_runtime)

    def maybe_update(self, t, out=None):
        due = (self.model is None and len(self._finished) >= self.min_train) or (self.model is not None and t >= self._next_fit)
        if not due:
            return
        if out is not None:
            self.flush(out)
        self._fit()
        self._next_fit = t + self.retrain_every
        self.fit_times.append(t)

    def _fit(self) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        idx = np.fromiter(self._finished, dtype=np.int64)
        model = HistGradientBoostingRegressor(**self.params)
        model.fit(self._F[idx], self._y[idx])
        self.model = model
        self._fast = _FastForest.verified(model, self._F[idx[::-1]])
        self.n_fits += 1

    def flush(self, out):
        if self._pending and self.model is not None:
            idx = np.asarray(self._pending, dtype=np.int64)
            out[idx] = np.exp(self.model.predict(self._F[idx]))
        self._pending.clear()

    def __repr__(self) -> str:
        return f"GBMPredictor(retrain_every={self.retrain_every:.0f}s, window={self.window})"


def make_predictor(name: str, **kwargs) -> Predictor:
    """Build a predictor from its short name: request, last2, user-ratio, gbm."""
    key = name.lower().replace("_", "-")
    if key == "request":
        return RequestPredictor()
    if key.startswith("last"):
        k = int(key[4:] or 2)
        return LastKPredictor(k)
    if key in {"user-ratio", "ratio"}:
        return UserRatioPredictor()
    if key == "gbm":
        return GBMPredictor(**kwargs)
    raise ValueError(f"unknown predictor {name!r}; choose request, last2, user-ratio or gbm")
