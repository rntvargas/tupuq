"""Command-line interface: ``tupuq <command> ...``.

Commands
--------
fetch       download and verify public traces
summary     describe one or more traces
replay      open-loop (shadow) replay of calibrators on a trace
simulate    closed-loop FCFS + EASY simulation with an advisor
recommend   advise a walltime limit for a new job from a site's history
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .advisor import recommend
from .calibrators import make_calibrator
from .datasets import TRACES, fetch, load
from .predictors import make_predictor
from .replay import predict_online, replay
from .simulator import AdvisorPolicy, RequestPolicy, simulate
from .trace import Trace, parse_slurm_duration, read_csv, read_sacct, read_swf

DEFAULT_CALIBRATORS = "static,rolling,aci,tracker,user-tracker"


def open_trace(spec: str, max_procs: int | None = None) -> Trace:
    """Open a registered trace name, an SWF file, a Slurm sacct export or a CSV file."""
    if spec in TRACES:
        return load(spec)
    path = Path(spec)
    if not path.exists():
        raise SystemExit(f"error: {spec!r} is neither a registered trace ({', '.join(sorted(TRACES))}) nor a file")
    name = path.name.lower()
    if name.endswith((".swf", ".swf.gz")):
        return read_swf(path)
    with open(path, encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    if "|" in first and "JobID" in first:
        return read_sacct(path, max_procs=max_procs)
    return read_csv(path, max_procs=max_procs)


def _calibrators(names: str, alpha: float, eta: float, oracle: bool) -> dict:
    cals = {}
    for raw in names.split(","):
        key = raw.strip()
        if not key:
            continue
        kwargs = {"eta": eta} if key in {"tracker", "user-tracker"} else {}
        cals[key] = make_calibrator(key, alpha, **kwargs)
    if oracle:
        cals["rolling-oracle"] = make_calibrator("rolling-oracle", alpha)
    return cals


def _duration(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        value = parse_slurm_duration(text)
        if value != value:  # NaN
            raise argparse.ArgumentTypeError(f"cannot parse duration {text!r}")
        return value


def cmd_fetch(args) -> int:
    for name in args.names:
        print(fetch(name, args.dir))
    return 0


def cmd_summary(args) -> int:
    rows = []
    for spec in args.traces:
        tr = open_trace(spec, args.max_procs)
        row = tr.summary()
        row["dropped_by_cleaning"] = sum(v for k, v in tr.meta.get("cleaning", {}).items() if k != "clipped_overrun")
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


def cmd_replay(args) -> int:
    trace = open_trace(args.trace, args.max_procs)
    pred = make_predictor(args.predictor)
    yhat = predict_online(trace, pred, min_limit=args.min_limit)
    cals = _calibrators(args.calibrators, args.alpha, args.eta, args.oracle)
    res = replay(trace, yhat, cals, min_limit=args.min_limit)
    table = res.table(window=args.window)
    print(f"# {trace.name}: {len(trace)} jobs, predictor={pred.name}, alpha={args.alpha}")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    if args.out:
        table.to_csv(args.out)
    if args.limits:
        cols = {"job_id": trace.jobs["job_id"], "user": trace.jobs["user"], "request": res.request, "runtime": res.runtime, "yhat": res.yhat}
        for name in res.names:
            cols[f"limit_{name}"] = res.limits[name]
            cols[f"killed_{name}"] = res.errors[name]
        pd.DataFrame(cols).to_csv(args.limits, index=False)
    return 0


def cmd_simulate(args) -> int:
    trace = open_trace(args.trace, args.max_procs)
    rows = []
    for policy_name in args.policies.split(","):
        key = policy_name.strip()
        if key == "request":
            policy = RequestPolicy()
        else:
            cal = None if key == "none" else make_calibrator(key, args.alpha, **({"eta": args.eta} if "tracker" in key else {}))
            policy = AdvisorPolicy(make_predictor(args.predictor), cal, min_limit=args.min_limit)
        res = simulate(trace, policy, mode=args.mode, bf_depth=args.bf_depth)
        rows.append(res.metrics())
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.out:
        table.to_csv(args.out, index=False)
    return 0


def cmd_recommend(args) -> int:
    history = open_trace(args.history, args.max_procs)
    user = args.user
    if pd.api.types.is_integer_dtype(history.jobs["user"]):
        try:
            user = int(user)
        except ValueError:
            pass
    out = recommend(
        history,
        user=user,
        request=args.request,
        procs=args.procs,
        queue=args.queue,
        alpha=args.alpha,
        predictor=args.predictor,
        calibrator=args.calibrator,
        min_limit=args.min_limit,
    )
    if args.json:
        clean = {k: (None if isinstance(v, float) and v != v else v) for k, v in out.items()}  # NaN -> null
        print(json.dumps(clean, indent=2, default=str))
    else:
        print(f"--time={out['slurm_time']}")
        print(
            f"# predicted runtime {out['predicted_runtime_s'] / 60:.1f} min; request {out['request_s'] / 60:.1f} min; "
            f"target kill rate {args.alpha:.0%}; kill rate over the history {out['history_kill_rate']:.2%}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tupuq", description="Risk-controlled walltime limits for HPC batch jobs.")
    p.add_argument("--version", action="version", version=f"tupuq {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download and verify public traces")
    f.add_argument("names", nargs="+", choices=sorted(TRACES))
    f.add_argument("--dir", default=None, help="cache directory (default: $TUPUQ_DATA or ~/.cache/tupuq)")
    f.set_defaults(func=cmd_fetch)

    def common(sp, trace_arg=True):
        if trace_arg:
            sp.add_argument("trace", help="registered trace name or path to an SWF, sacct or CSV file")
        sp.add_argument("--predictor", default="last2", help="request, last2 (default), user-ratio or gbm")
        sp.add_argument("--alpha", type=float, default=0.05, help="target kill rate (default 0.05)")
        sp.add_argument("--eta", type=float, default=0.05, help="tracker step size (default 0.05)")
        sp.add_argument("--min-limit", type=float, default=60.0, help="smallest limit in seconds (default 60)")
        sp.add_argument("--max-procs", type=int, default=None, help="machine size, if the file does not state it")

    s = sub.add_parser("summary", help="describe traces")
    s.add_argument("traces", nargs="+")
    s.add_argument("--max-procs", type=int, default=None)
    s.set_defaults(func=cmd_summary)

    r = sub.add_parser("replay", help="open-loop replay of calibrators")
    common(r)
    r.add_argument("--calibrators", default=DEFAULT_CALIBRATORS)
    r.add_argument("--oracle", action="store_true", help="add the leaky rolling-oracle diagnostic")
    r.add_argument("--window", type=int, default=1000, help="window for rolling kill rates")
    r.add_argument("--out", help="write the metrics table to this CSV file")
    r.add_argument("--limits", help="write per-job limits and kills to this CSV file")
    r.set_defaults(func=cmd_replay)

    m = sub.add_parser("simulate", help="closed-loop FCFS + EASY simulation")
    common(m)
    m.add_argument("--policies", default="request,tracker", help="comma list: request, none, static, rolling, aci, tracker, user-tracker")
    m.add_argument("--mode", default="enforce", choices=["enforce", "advisory"])
    m.add_argument("--bf-depth", type=int, default=None, help="queued jobs examined per backfilling pass")
    m.add_argument("--out", help="write the metrics table to this CSV file")
    m.set_defaults(func=cmd_simulate)

    a = sub.add_parser("recommend", help="advise a limit for a new job")
    a.add_argument("--history", required=True, help="site history: sacct export, SWF or CSV")
    a.add_argument("--user", required=True)
    a.add_argument("--request", required=True, type=_duration, help="requested limit, seconds or [D-]HH:MM:SS")
    a.add_argument("--procs", required=True, type=int)
    a.add_argument("--queue", type=int, default=-1)
    a.add_argument("--predictor", default="last2", help="request, last2 (default), user-ratio or gbm")
    a.add_argument("--calibrator", default="user-tracker")
    a.add_argument("--alpha", type=float, default=0.05)
    a.add_argument("--min-limit", type=float, default=60.0)
    a.add_argument("--max-procs", type=int, default=None)
    a.add_argument("--json", action="store_true", help="print all details as JSON")
    a.set_defaults(func=cmd_recommend)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
