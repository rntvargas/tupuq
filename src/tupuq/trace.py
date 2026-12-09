"""Workload traces in a canonical form.

A :class:`Trace` wraps a :class:`pandas.DataFrame` with one row per job.
Times are in seconds and ``submit`` is measured from the start of the trace.
Required columns: ``submit``, ``wait``, ``runtime``, ``request`` (the
walltime limit the user asked for), ``procs`` and ``user``. Optional columns
(``job_id``, ``queue``, ``partition``, ``app``, ``status``) are filled with
defaults when absent.

Readers are provided for the Standard Workload Format (SWF) of the Parallel
Workloads Archive, for Slurm ``sacct`` exports and for generic CSV files.
"""

from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "Trace",
    "read_swf",
    "read_sacct",
    "read_csv",
    "clean_trace",
    "parse_slurm_duration",
    "SWF_FIELDS",
]

#: The 18 fields of a Standard Workload Format record, in file order.
SWF_FIELDS = (
    "job_id",
    "submit",
    "wait",
    "runtime",
    "alloc_procs",
    "avg_cpu",
    "used_mem",
    "req_procs",
    "request",
    "req_mem",
    "status",
    "user",
    "group",
    "app",
    "queue",
    "partition",
    "prev_job",
    "think_time",
)

REQUIRED = ("submit", "wait", "runtime", "request", "procs", "user")
OPTIONAL_DEFAULTS = {"queue": -1, "partition": -1, "app": -1, "status": -1}

_HEADER = re.compile(r"^;\s*([A-Za-z]+)\s*:\s*(.*?)\s*$")


@dataclass
class Trace:
    """A batch workload: one row per job, sorted by submission time."""

    jobs: pd.DataFrame
    name: str = "trace"
    max_procs: int | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [c for c in REQUIRED if c not in self.jobs.columns]
        if missing:
            raise ValueError(f"trace {self.name!r} lacks required columns: {', '.join(missing)}")
        jobs = self.jobs.copy()
        if "job_id" not in jobs.columns:
            jobs["job_id"] = np.arange(1, len(jobs) + 1, dtype=np.int64)
        for col, default in OPTIONAL_DEFAULTS.items():
            if col not in jobs.columns:
                jobs[col] = default
        jobs = jobs.sort_values(["submit", "job_id"], kind="mergesort").reset_index(drop=True)
        self.jobs = jobs
        if self.max_procs is None and len(jobs):
            self.max_procs = int(jobs["procs"].max())

    def __len__(self) -> int:
        return len(self.jobs)

    def __repr__(self) -> str:
        return f"Trace({self.name!r}, jobs={len(self)}, max_procs={self.max_procs})"

    def array(self, column: str, dtype=float) -> np.ndarray:
        """Return one column as a NumPy array."""
        return self.jobs[column].to_numpy(dtype)

    @property
    def start(self) -> np.ndarray:
        """Historical start times (``submit + wait``)."""
        return self.array("submit") + self.array("wait")

    @property
    def epoch_offset(self) -> float:
        """Seconds to add to ``submit`` to obtain local wall-clock time (0 if unknown)."""
        return float(self.meta.get("epoch_offset", 0.0))

    def user_codes(self) -> tuple[np.ndarray, int]:
        """Integer codes 0..U-1 for the ``user`` column, and U."""
        codes, uniques = pd.factorize(self.jobs["user"], sort=False)
        return codes.astype(np.int64), len(uniques)

    def subset(self, first: int | None = None, *, start_day: float = 0.0, days: float | None = None) -> "Trace":
        """Return the jobs submitted in a time window and/or the first ``first`` of them.

        Submission times of the subset are shifted so that its first job is
        submitted at time zero.
        """
        jobs = self.jobs
        t0 = jobs["submit"].min() + start_day * 86400.0
        mask = jobs["submit"] >= t0
        if days is not None:
            mask &= jobs["submit"] < t0 + days * 86400.0
        sub = jobs[mask]
        if first is not None:
            sub = sub.iloc[:first]
        sub = sub.copy()
        shift = float(sub["submit"].min()) if len(sub) else 0.0
        sub["submit"] = sub["submit"] - shift
        meta = dict(self.meta)
        meta["epoch_offset"] = self.epoch_offset + shift
        meta["subset"] = {"first": first, "start_day": start_day, "days": days}
        return Trace(sub.reset_index(drop=True), self.name, self.max_procs, meta)

    def summary(self) -> dict:
        """Descriptive statistics used in Table 1 of the paper."""
        j = self.jobs
        runtime = j["runtime"].to_numpy(float)
        request = j["request"].to_numpy(float)
        procs = j["procs"].to_numpy(float)
        span = float(j["submit"].max() - j["submit"].min()) if len(j) else 0.0
        util = np.minimum(runtime, request) / request
        load = float((procs * runtime).sum() / (self.max_procs * span)) if span > 0 and self.max_procs else float("nan")
        return {
            "trace": self.name,
            "jobs": int(len(j)),
            "users": int(j["user"].nunique()),
            "max_procs": int(self.max_procs or 0),
            "days": span / 86400.0,
            "median_utilization": float(np.median(util)) if len(j) else float("nan"),
            "hit_limit": float(np.mean(runtime >= request)) if len(j) else float("nan"),
            "offered_load": load,
        }


def _to_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value.split()[0]))
    except (ValueError, IndexError):
        return None


def read_swf(path: str | Path, name: str | None = None, *, clean: bool = True, **clean_kwargs) -> Trace:
    """Read a Standard Workload Format file (plain or gzip-compressed).

    The requested processor count is used when present, the allocated count
    otherwise. Header fields (``MaxProcs``, ``UnixStartTime``, ``TimeZone``)
    are kept in ``trace.meta``. With ``clean=True`` (default) the trace is
    passed through :func:`clean_trace`.
    """
    path = Path(path)
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace")

    header: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith(";"):
            m = _HEADER.match(line)
            if m and m.group(1) not in header:
                header[m.group(1)] = m.group(2)

    df = pd.read_csv(io.StringIO(text), sep=r"\s+", comment=";", header=None, names=SWF_FIELDS)
    essential = ["job_id", "submit", "wait", "runtime", "alloc_procs", "req_procs", "request", "user"]
    if df[essential].isna().any().any():
        bad = int(df[essential].isna().any(axis=1).sum())
        raise ValueError(f"{path.name}: {bad} SWF records have fewer than 18 fields")

    req_procs = df["req_procs"].to_numpy(np.int64)
    alloc = df["alloc_procs"].to_numpy(np.int64)
    jobs = pd.DataFrame(
        {
            "job_id": df["job_id"].astype(np.int64),
            "submit": df["submit"].astype(float),
            "wait": df["wait"].astype(float),
            "runtime": df["runtime"].astype(float),
            "request": df["request"].astype(float),
            "procs": np.where(req_procs > 0, req_procs, alloc),
            "user": df["user"].astype(np.int64),
            "queue": df["queue"].fillna(-1).astype(np.int64),
            "partition": df["partition"].fillna(-1).astype(np.int64),
            "app": df["app"].fillna(-1).astype(np.int64),
            "status": df["status"].fillna(-1).astype(np.int64),
        }
    )
    max_procs = _to_int(header.get("MaxProcs")) or _to_int(header.get("MaxNodes"))
    unix_start = _to_int(header.get("UnixStartTime")) or 0
    tz = _to_int(header.get("TimeZone")) or 0
    meta = {
        "source": str(path),
        "format": "swf",
        "header": header,
        "epoch_offset": float(unix_start + tz),
    }
    stem = path.name
    for suffix in (".gz", ".swf"):
        stem = stem[: -len(suffix)] if stem.endswith(suffix) else stem
    trace = Trace(jobs, name=name or stem, max_procs=max_procs, meta=meta)
    return clean_trace(trace, **clean_kwargs) if clean else trace


def clean_trace(
    trace: Trace,
    *,
    overrun_tolerance: float = 0.05,
    overrun_grace: float = 300.0,
    drop_cancelled: bool = False,
    min_runtime: float = 1.0,
) -> Trace:
    """Remove records that cannot be replayed and clip small limit overruns.

    Rules, applied in order (counts are stored in ``trace.meta['cleaning']``):

    * runtime below ``min_runtime``, no request, no processors, unknown wait;
    * more processors than the machine has;
    * cancelled jobs (status 5), only if ``drop_cancelled``;
    * runtime above ``request * (1 + overrun_tolerance) + overrun_grace``:
      the request was evidently not enforced, so the record is dropped;
    * smaller overruns are clipped to the request (the job hit its limit).
    """
    j = trace.jobs
    keep = np.ones(len(j), dtype=bool)
    report: dict[str, int] = {}

    def rule(label: str, mask) -> None:
        mask = np.asarray(mask, dtype=bool)
        report[label] = int((keep & mask).sum())
        keep[mask] = False

    rule("short_runtime", j["runtime"] < min_runtime)
    rule("no_request", j["request"] <= 0)
    rule("no_procs", j["procs"] <= 0)
    rule("unknown_wait", (j["wait"] < 0) | (j["submit"] < 0))
    if trace.max_procs:
        rule("too_wide", j["procs"] > trace.max_procs)
    if drop_cancelled:
        rule("cancelled", j["status"] == 5)
    rule("request_not_enforced", j["runtime"] > j["request"] * (1.0 + overrun_tolerance) + overrun_grace)

    jobs = j[keep].copy()
    over = jobs["runtime"] > jobs["request"]
    report["clipped_overrun"] = int(over.sum())
    jobs.loc[over, "runtime"] = jobs.loc[over, "request"]

    meta = dict(trace.meta)
    meta["cleaning"] = report
    meta["raw_jobs"] = int(len(j))
    return Trace(jobs.reset_index(drop=True), trace.name, trace.max_procs, meta)


_DURATION = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")


def parse_slurm_duration(value: str) -> float:
    """Parse a Slurm duration (``[D-]HH:MM:SS``, ``MM:SS`` or minutes) to seconds.

    ``UNLIMITED``, ``Partition_Limit``, ``INVALID`` and empty strings give NaN.
    """
    s = str(value).strip()
    if not s or s.upper() in {"UNLIMITED", "PARTITION_LIMIT", "INVALID", "NONE", "NAN"}:
        return float("nan")
    if s.isdigit():  # plain minutes, as accepted by --time
        return float(s) * 60.0
    m = _DURATION.match(s)
    if not m:
        # D-HH form without minutes, e.g. "2-12"
        m2 = re.match(r"^(\d+)-(\d+)$", s)
        if m2:
            return int(m2.group(1)) * 86400.0 + int(m2.group(2)) * 3600.0
        return float("nan")
    days, hours, minutes, seconds = m.groups()
    if hours is None:  # MM:SS
        return int(minutes) * 60.0 + float(seconds) + int(days or 0) * 86400.0
    return int(days or 0) * 86400.0 + int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)


_SACCT_STATUS = {"COMPLETED": 1, "TIMEOUT": 1, "FAILED": 0, "OUT_OF_MEMORY": 0, "NODE_FAIL": 0, "CANCELLED": 5, "PREEMPTED": 5}


def read_sacct(
    path: str | Path,
    name: str | None = None,
    *,
    procs_column: str = "NCPUS",
    max_procs: int | None = None,
    clean: bool = True,
    **clean_kwargs,
) -> Trace:
    """Read a pipe-separated Slurm accounting export.

    Produce the file with, for example::

        sacct -a -X --parsable2 -S 2026-01-01 -E now \\
              --format=JobID,User,Partition,Submit,Start,End,Elapsed,Timelimit,NCPUS,State > jobs.txt

    Job steps (IDs containing a dot) and jobs that never started are skipped.
    """
    path = Path(path)
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False)
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    needed = ["JobID", "User", "Submit", "Start", "Elapsed", "Timelimit", procs_column]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: sacct export lacks fields {', '.join(missing)}")
    df = df[~df["JobID"].str.contains(r"\.", regex=True)]
    submit = pd.to_datetime(df["Submit"], errors="coerce")
    start = pd.to_datetime(df["Start"], errors="coerce")
    ok = submit.notna() & start.notna()
    df, submit, start = df[ok], submit[ok], start[ok]
    t0 = submit.min()
    state = df["State"].str.split().str[0] if "State" in df.columns else pd.Series("", index=df.index)
    jobs = pd.DataFrame(
        {
            "job_id": np.arange(1, len(df) + 1, dtype=np.int64),
            "slurm_id": df["JobID"].to_numpy(),
            "submit": (submit - t0).dt.total_seconds().to_numpy(float),
            "wait": (start - submit).dt.total_seconds().to_numpy(float),
            "runtime": df["Elapsed"].map(parse_slurm_duration).to_numpy(float),
            "request": df["Timelimit"].map(parse_slurm_duration).to_numpy(float),
            "procs": pd.to_numeric(df[procs_column], errors="coerce").fillna(0).astype(np.int64).to_numpy(),
            "user": df["User"].to_numpy(),
            "queue": pd.factorize(df["Partition"])[0] if "Partition" in df.columns else -1,
            "status": state.map(lambda s: _SACCT_STATUS.get(s, -1)).to_numpy(),
            "state": state.to_numpy(),
        }
    )
    jobs["request"] = jobs["request"].fillna(-1.0)
    meta = {"source": str(path), "format": "sacct", "epoch_offset": float(t0.timestamp())}
    trace = Trace(jobs, name=name or path.stem, max_procs=max_procs, meta=meta)
    return clean_trace(trace, **clean_kwargs) if clean else trace


def read_csv(
    path: str | Path,
    name: str | None = None,
    *,
    columns: dict[str, str] | None = None,
    max_procs: int | None = None,
    clean: bool = True,
    **clean_kwargs,
) -> Trace:
    """Read a CSV file whose columns map onto the canonical schema.

    ``columns`` maps canonical names to file column names, e.g.
    ``{"submit": "submit_time", "runtime": "elapsed_s"}``. Times must be in
    seconds.
    """
    df = pd.read_csv(path)
    if columns:
        df = df.rename(columns={v: k for k, v in columns.items()})
    trace = Trace(df, name=name or Path(path).stem, max_procs=max_procs, meta={"source": str(path), "format": "csv"})
    return clean_trace(trace, **clean_kwargs) if clean else trace
