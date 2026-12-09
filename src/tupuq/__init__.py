"""Tupuq: risk-controlled walltime limits for HPC batch jobs.

Tupuq turns any runtime predictor into walltime limits whose kill rate is
controlled online, with feedback that arrives only when jobs end. It provides
leakage-safe event-time replay of workload traces, online conformal
calibrators, and a closed-loop FCFS + EASY-backfilling simulator.

The name comes from the Quechua verb *tupuy*, "to measure".
"""

__version__ = "0.1.0"

from .advisor import format_slurm_time, recommend
from .calibrators import (
    INF,
    Calibrator,
    DelayedACI,
    FixedFactor,
    GroupQuantileTracker,
    NoCalibration,
    OracleRollingConformal,
    QuantileTracker,
    RollingConformal,
    StaticConformal,
    conformal_quantile,
    make_calibrator,
)
from .datasets import available, fetch, load
from .history import FEATURE_NAMES, History
from .predictors import GBMPredictor, LastKPredictor, Predictor, RequestPredictor, UserRatioPredictor, make_predictor
from .replay import OnlineState, ReplayResult, limit_from_q, predict_online, replay
from .simulator import AdvisorPolicy, Policy, RequestPolicy, SimResult, simulate
from .synthetic import synthetic_trace
from .trace import Trace, clean_trace, parse_slurm_duration, read_csv, read_sacct, read_swf

__all__ = [
    "__version__",
    "Trace",
    "read_swf",
    "read_sacct",
    "read_csv",
    "clean_trace",
    "parse_slurm_duration",
    "available",
    "fetch",
    "load",
    "History",
    "FEATURE_NAMES",
    "Predictor",
    "RequestPredictor",
    "LastKPredictor",
    "UserRatioPredictor",
    "GBMPredictor",
    "make_predictor",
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
    "predict_online",
    "replay",
    "ReplayResult",
    "OnlineState",
    "limit_from_q",
    "Policy",
    "RequestPolicy",
    "AdvisorPolicy",
    "simulate",
    "SimResult",
    "recommend",
    "format_slurm_time",
    "synthetic_trace",
]
