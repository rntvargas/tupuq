import numpy as np
import pytest

from tupuq import (
    GBMPredictor,
    LastKPredictor,
    OracleRollingConformal,
    QuantileTracker,
    RequestPredictor,
    RollingConformal,
    UserRatioPredictor,
    predict_online,
    recommend,
    replay,
)
from tupuq.replay import limit_from_q

from conftest import make_trace


def test_lastk_uses_only_finished_jobs():
    # user 1: job A runs 0..1000, job B submitted at 500 (A unfinished), job C at 2000.
    tr = make_trace([(0, 0, 1000, 5000, 1, 1), (500, 0, 300, 5000, 1, 1), (2000, 0, 100, 5000, 1, 1)])
    y = predict_online(tr, LastKPredictor(2))
    assert y[0] == 5000  # no history: the request
    assert y[1] == 5000  # A has not finished at t=500: no leakage
    assert y[2] == pytest.approx((1000 + 300) / 2)


def test_predictions_are_clipped():
    tr = make_trace([(0, 0, 10, 30, 1, 1), (100, 0, 10, 30000, 1, 1)])
    y = predict_online(tr, LastKPredictor(2), min_limit=60)
    assert y[0] == 30  # never above the request, even below min_limit
    assert y[1] == 60  # never below min_limit


def test_request_predictor_with_infinite_q_is_status_quo(small_synthetic):
    y = predict_online(small_synthetic, RequestPredictor())
    assert np.all(y == small_synthetic.array("request"))
    assert limit_from_q(100.0, 500.0, float("inf"), 60.0) == 500.0
    assert limit_from_q(100.0, 500.0, 0.0, 60.0) == 100.0
    assert limit_from_q(10.0, 500.0, 0.0, 60.0) == 60.0


def test_replay_kill_rates_near_target(small_synthetic):
    y = predict_online(small_synthetic, UserRatioPredictor())
    res = replay(small_synthetic, y, {"tracker": QuantileTracker(0.1, warmup=300), "rolling": RollingConformal(0.1, window=500)})
    for name in res.names:
        assert abs(res.kill_rate(name) - 0.1) < 0.03
        assert res.limits[name].max() <= small_synthetic.array("request").max()
        assert np.all(res.limits[name] <= res.request + 1e-9)
    # errors are exactly the jobs whose runtime exceeds their limit
    assert np.array_equal(res.errors["tracker"], res.runtime > res.limits["tracker"] * (1 + 1e-9))
    table = res.table()
    assert {"kill_rate", "worst_window", "reserved_vs_request"} <= set(table.columns)


def test_oracle_is_flagged_and_feedback_modes(small_synthetic):
    y = predict_online(small_synthetic, LastKPredictor(2))
    res = replay(small_synthetic, y, {"oracle": OracleRollingConformal(0.1), "tracker": QuantileTracker(0.1)})
    assert res.deployable["oracle"] is False
    assert res.feedback == {"oracle": "oracle", "tracker": "early"}
    assert res.max_in_flight["oracle"] == 0 and res.max_in_flight["tracker"] > 0


def test_gbm_online_runs_and_never_sees_unfinished_jobs(small_synthetic):
    gbm = GBMPredictor(retrain_every=5 * 86400, min_train=300, max_iter=30)
    y = predict_online(small_synthetic, gbm)
    assert gbm.n_fits >= 2
    assert np.all((y >= 60) | (y == small_synthetic.array("request")))
    # every fit used only jobs whose end time precedes the fit time
    ends = small_synthetic.start + small_synthetic.array("runtime")
    assert len(gbm.fit_times) == gbm.n_fits
    assert min(gbm.fit_times) >= np.sort(ends)[gbm.min_train - 1]


def test_fast_forest_matches_sklearn(small_synthetic):
    gbm = GBMPredictor(retrain_every=5 * 86400, min_train=300, max_iter=40)
    predict_online(small_synthetic, gbm)
    assert gbm._fast is not None
    X = gbm._F[:200]
    ref = gbm.model.predict(X)
    got = np.array([gbm._fast.predict_one(x) for x in X])
    assert np.allclose(ref, got, atol=1e-9)


def test_recommend_end_to_end(small_synthetic):
    user = small_synthetic.jobs["user"].iloc[-1]
    out = recommend(small_synthetic, user=user, request=4 * 3600, procs=4, alpha=0.05, predictor="last2", calibrator="tracker")
    assert 60 <= out["limit_s"] <= 4 * 3600
    assert out["slurm_time"].count(":") == 2
    assert abs(out["history_kill_rate"] - 0.05) < 0.03
    unseen = recommend(small_synthetic, user="nobody", request=3600, procs=1, predictor="user-ratio", calibrator="user-tracker")
    assert unseen["known_user"] is False and unseen["limit_s"] <= 3600
