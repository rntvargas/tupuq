"""Reproduce every number and figure input of the Tupuq paper.

Usage (from the repository root):

    python paper/run_experiments.py predictors   # Table: predictor comparison
    python paper/run_experiments.py openloop     # Table 2, Figure 2, alpha and eta sweeps
    python paper/run_experiments.py closedloop   # Figure 3 (FCFS + EASY simulations)
    python paper/run_experiments.py adoption     # partial adoption: do followers of the advice gain?
    python paper/run_experiments.py all

Traces are downloaded (and checksum-verified) into ``$TUPUQ_DATA``
(default ``data/swf``). Results go to ``paper/results``. Runs use several
processes; set ``TUPUQ_WORKERS`` to change how many.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process

import numpy as np
import pandas as pd

import tupuq as tq

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "paper" / "results"
DATA = Path(os.environ.get("TUPUQ_DATA", ROOT / "data" / "swf"))
TRACES = ["SDSC-SP2", "CTC-SP2", "HPC2N", "SDSC-BLUE"]
PREDICTORS = ["last2", "user-ratio", "gbm"]
MAIN_PREDICTOR = os.environ.get("TUPUQ_PREDICTOR", "last2")
ALPHA = 0.05
WORKERS = int(os.environ.get("TUPUQ_WORKERS", "7"))

_traces: dict[str, tq.Trace] = {}


def load(name: str) -> tq.Trace:
    if name not in _traces:
        _traces[name] = tq.load(name, DATA)
    return _traces[name]


def predictions(name: str, predictor: str) -> np.ndarray:
    """Leakage-safe predictions, cached on disk."""
    path = RESULTS / f"pred_{name}_{predictor}.npy"
    if path.exists():
        return np.load(path)
    y = tq.predict_online(load(name), tq.make_predictor(predictor))
    np.save(path, y)
    return y


def calibrator_set(alpha: float) -> dict[str, tq.Calibrator]:
    return {
        "x2": tq.FixedFactor(2.0),
        "x3": tq.FixedFactor(3.0),
        "static": tq.StaticConformal(alpha, n_cal=2000),
        "rolling": tq.RollingConformal(alpha, window=2000),
        "rolling-oracle": tq.OracleRollingConformal(alpha, window=2000),
        "aci": tq.DelayedACI(alpha, gamma=0.005, window=2000),
        "tracker": tq.QuantileTracker(alpha, eta=0.05),
        "user-tracker": tq.GroupQuantileTracker(alpha, eta=0.05, eta_group=0.1),
    }


# ----------------------------------------------------------------------------- stage: predictors
def _task_predictor(args):
    name, predictor = args
    t0 = time.time()
    y = predictions(name, predictor)
    tr = load(name)
    r = tr.array("runtime")
    err = np.log(r) - np.log(y)
    res = tq.replay(tr, y, {"tracker": tq.QuantileTracker(ALPHA, eta=0.05)})
    m = res.metrics("tracker")
    return {
        "trace": name,
        "predictor": predictor,
        "median_abs_log_error": float(np.median(np.abs(err))),
        "underestimated": float(np.mean(err > 1e-9)),
        "tracker_kill_rate": m["kill_rate"],
        "tracker_reserved_vs_request": m["reserved_vs_request"],
        "tracker_slack_removed": m["slack_removed"],
        "seconds": time.time() - t0,
    }


def stage_predictors() -> None:
    tasks = [(n, p) for n in TRACES for p in ["request"] + PREDICTORS]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(_task_predictor, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "predictors.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# ----------------------------------------------------------------------------- stage: open loop
def _task_openloop(args):
    kind, name, extra = args
    tr = load(name)
    y = predictions(name, MAIN_PREDICTOR)
    if kind == "main":
        res = tq.replay(tr, y, calibrator_set(ALPHA))
        table = res.table(window=1000).reset_index()
        table.insert(0, "trace", name)
        table["bound"] = np.nan
        table.loc[table.calibrator == "tracker", "bound"] = res.bound("tracker", 0.05)
        table["max_in_flight"] = table.calibrator.map(res.max_in_flight)
        days = (res.submit - res.submit[0]) / 86400.0
        series = {"days": days}
        n_seen = np.arange(1, len(days) + 1)
        for c in ["static", "rolling", "aci", "tracker", "user-tracker", "rolling-oracle"]:
            series[c] = res.rolling_kill_rate(c, 1000)
            series[f"cum_{c}"] = np.cumsum(res.errors[c]) / n_seen
        step = max(1, len(days) // 1500)
        pd.DataFrame(series).iloc[::step].to_csv(RESULTS / f"rolling_{name}.csv", index=False)
        users = []
        for c in ["static", "rolling", "aci", "tracker", "user-tracker"]:
            for v in res.user_kill_rates(c, 50):
                users.append({"trace": name, "calibrator": c, "user_kill_rate": v})
        return {"table": table, "users": pd.DataFrame(users)}
    if kind == "alpha":
        alpha = extra
        cals = {
            "static": tq.StaticConformal(alpha, n_cal=2000),
            "rolling": tq.RollingConformal(alpha, window=2000),
            "aci": tq.DelayedACI(alpha, gamma=0.005, window=2000),
            "tracker": tq.QuantileTracker(alpha, eta=0.05),
            "user-tracker": tq.GroupQuantileTracker(alpha, eta=0.05, eta_group=0.1),
        }
        res = tq.replay(tr, y, cals)
        t = res.table(window=1000).reset_index()
        t.insert(0, "alpha", alpha)
        t.insert(0, "trace", name)
        return {"alpha": t}
    if kind == "eta":
        eta = extra
        res = tq.replay(tr, y, {"tracker": tq.QuantileTracker(ALPHA, eta=eta)})
        t = res.table(window=1000).reset_index()
        t.insert(0, "eta", eta)
        t.insert(0, "trace", name)
        t["bound"] = res.bound("tracker", eta)
        return {"eta": t}
    raise ValueError(kind)


def stage_openloop() -> None:
    for n in TRACES:  # predictions first, so workers only read the cache
        predictions(n, MAIN_PREDICTOR)
    tasks = [("main", n, None) for n in TRACES]
    tasks += [("alpha", n, a) for n in TRACES for a in [0.01, 0.02, 0.05, 0.1, 0.2]]
    tasks += [("eta", n, e) for n in TRACES for e in [0.01, 0.02, 0.05, 0.1, 0.2]]
    out = {"table": [], "users": [], "alpha": [], "eta": []}
    with ProcessPoolExecutor(WORKERS) as ex:
        for part in ex.map(_task_openloop, tasks):
            for k, v in part.items():
                out[k].append(v)
    pd.concat(out["table"]).to_csv(RESULTS / "openloop_main.csv", index=False)
    pd.concat(out["users"]).to_csv(RESULTS / "openloop_users.csv", index=False)
    pd.concat(out["alpha"]).to_csv(RESULTS / "openloop_alpha.csv", index=False)
    pd.concat(out["eta"]).to_csv(RESULTS / "openloop_eta.csv", index=False)
    main = pd.concat(out["table"])
    cols = ["trace", "calibrator", "kill_rate", "worst_window", "share_windows_above_2alpha", "user_p90", "reserved_vs_request", "bound"]
    print(main[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# ----------------------------------------------------------------------------- stage: closed loop
ENFORCE_ALPHAS = [0.005, 0.01, 0.02, 0.05]
ADVISORY_ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.5]


def _task_closed(args):
    name, label, mode, alpha, requeue = args
    tr = load(name)
    t0 = time.time()
    if label == "request":
        policy = tq.RequestPolicy()
    elif label == "uncalibrated":
        policy = tq.AdvisorPolicy(tq.make_predictor(MAIN_PREDICTOR), None, name=f"{MAIN_PREDICTOR}-uncalibrated")
    else:
        policy = tq.AdvisorPolicy(tq.make_predictor(MAIN_PREDICTOR), tq.QuantileTracker(alpha, eta=0.05), name=f"{MAIN_PREDICTOR}+tracker")
    res = tq.simulate(tr, policy, mode=mode, requeue=requeue)
    m = res.metrics()
    m.update({"label": label, "alpha": alpha, "requeue": requeue, "seconds": time.time() - t0})
    return m


def stage_closedloop() -> None:
    tasks = []
    for n in TRACES:
        tasks.append((n, "request", "advisory", None, "tail"))
        tasks.append((n, "uncalibrated", "advisory", None, "tail"))
        tasks += [(n, "tracker", "advisory", a, "tail") for a in ADVISORY_ALPHAS]
        tasks += [(n, "tracker", "enforce", a, rq) for a in ENFORCE_ALPHAS for rq in ["tail", "original"]]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(_task_closed, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "closedloop.csv", index=False)
    cols = ["trace", "label", "mode", "alpha", "requeue", "kill_rate", "overrun_rate", "mean_wait_h", "mean_bsld", "wasted_frac", "reserved_vs_request"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


ADOPTION_SEEDS = [0, 1, 2, 3, 4]


def _task_adoption(args):
    name, alpha, seed = args
    tr = load(name)
    base = tq.simulate(tr, tq.RequestPolicy(), mode="enforce")
    policy = tq.AdvisorPolicy(tq.make_predictor(MAIN_PREDICTOR), tq.QuantileTracker(alpha, eta=0.05), adoption=0.1, seed=seed)
    res = tq.simulate(tr, policy, mode="enforce")
    rows = []
    for group, mask in [("adopters", res.advised), ("others", ~res.advised)]:
        m, b = res.metrics(mask=mask), base.metrics(mask=mask)
        rows.append(
            {
                "trace": name,
                "alpha": alpha,
                "seed": seed,
                "group": group,
                "jobs": m["jobs"],
                "kill_rate": m["kill_rate"],
                "mean_wait_h": m["mean_wait_h"],
                "base_mean_wait_h": b["mean_wait_h"],
                "mean_bsld": m["mean_bsld"],
                "base_mean_bsld": b["mean_bsld"],
                "reserved_vs_request": m["reserved_vs_request"],
            }
        )
    return rows


def stage_adoption() -> None:
    """Partial adoption: 10% of users (five random draws) follow enforced advice."""
    tasks = [(n, a, sd) for n in TRACES for a in [0.01, 0.05] for sd in ADOPTION_SEEDS]
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = [r for part in ex.map(_task_adoption, tasks) for r in part]
    df = pd.DataFrame(rows)
    df["wait_change"] = df["mean_wait_h"] / df["base_mean_wait_h"] - 1
    df["bsld_change"] = df["mean_bsld"] / df["base_mean_bsld"] - 1
    df.to_csv(RESULTS / "adoption.csv", index=False)
    summary = df.groupby(["trace", "alpha", "group"])[["jobs", "kill_rate", "wait_change", "bsld_change", "reserved_vs_request"]].agg(["mean", "min", "max"])
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))


def stage_tables() -> None:
    rows = []
    for n in TRACES:
        tr = load(n)
        s = tr.summary()
        s["raw_records"] = tr.meta.get("raw_jobs")
        s["dropped"] = sum(v for k, v in tr.meta["cleaning"].items() if k != "clipped_overrun")
        s["clipped"] = tr.meta["cleaning"]["clipped_overrun"]
        rows.append(s)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "traces.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


STAGES = {
    "tables": stage_tables,
    "predictors": stage_predictors,
    "openloop": stage_openloop,
    "closedloop": stage_closedloop,
    "adoption": stage_adoption,
}

if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["all"]
    order = list(STAGES) if "all" in wanted else wanted
    for stage in order:
        t0 = time.time()
        print(f"== {stage}", flush=True)
        STAGES[stage]()
        print(f"== {stage} done in {time.time() - t0:.0f}s", flush=True)
