"""Advise Slurm ``--time`` values from a site's accounting history.

The script writes a synthetic accounting export in the format of
``sacct --parsable2`` (one year of jobs from 40 users on a 256-core cluster)
and asks Tupuq for limits for new jobs, exactly as ``tupuq recommend`` would.
To advise jobs on a real cluster, replace the file by your own export::

    sacct -a -X --parsable2 -S 2026-01-01 -E now \\
          --format=JobID,User,Partition,Submit,Start,End,Elapsed,Timelimit,NCPUS,State > jobs.txt

Run: ``python examples/slurm_advisor.py [output-file]``
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

import tupuq as tq
from tupuq.cli import main


def slurm_duration(seconds: float) -> str:
    """Seconds as Slurm prints them: ``[D-]HH:MM:SS``."""
    s = int(round(seconds))
    days, s = divmod(s, 86400)
    hours, s = divmod(s, 3600)
    minutes, s = divmod(s, 60)
    hms = f"{hours:02d}:{minutes:02d}:{s:02d}"
    return f"{days}-{hms}" if days else hms


def write_sacct(trace: tq.Trace, path: Path, start: str = "2026-01-05T08:00:00") -> None:
    """Write a trace as a pipe-separated ``sacct`` export."""
    j = trace.jobs
    t0 = pd.Timestamp(start)
    request = j["request"].map(lambda r: 60.0 * math.ceil(r / 60.0))  # Slurm limits are whole minutes
    runtime = j["runtime"].round().clip(lower=1.0)
    submit = t0 + pd.to_timedelta(j["submit"].round(), unit="s")
    begin = submit + pd.to_timedelta(j["wait"].round(), unit="s")
    end = begin + pd.to_timedelta(runtime, unit="s")
    fmt = "%Y-%m-%dT%H:%M:%S"
    table = pd.DataFrame(
        {
            "JobID": 100000 + j["job_id"],
            "User": j["user"].map(lambda u: f"user{u:02d}"),
            "Partition": "compute",
            "Submit": submit.dt.strftime(fmt),
            "Start": begin.dt.strftime(fmt),
            "End": end.dt.strftime(fmt),
            "Elapsed": runtime.map(slurm_duration),
            "Timelimit": request.map(slurm_duration),
            "NCPUS": j["procs"],
            "State": ["TIMEOUT" if r >= q else "COMPLETED" for r, q in zip(runtime, request)],
        }
    )
    table.to_csv(path, sep="|", index=False)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo_sacct.txt")
    write_sacct(tq.synthetic_trace(12000, n_users=40, max_procs=256, load=0.8, seed=7), out)
    history = tq.read_sacct(out, max_procs=256)  # what `tupuq recommend` reads
    print(f"wrote {out}: {len(history)} jobs of {history.jobs['user'].nunique()} users\n")

    print("Advice for a new 16-core job requesting 08:00:00, target kill rate 5%:")
    print(f"{'user':<8}{'jobs':>6}{'median runtime':>16}{'prediction':>12}{'--time':>10}{'user kill rate':>16}")
    for user in history.jobs["user"].value_counts().index[:6]:
        r = tq.recommend(history, user=user, request=8 * 3600, procs=16, alpha=0.05)
        runs = history.jobs.loc[history.jobs["user"] == user, "runtime"]
        print(
            f"{user:<8}{r['user_jobs_in_history']:>6}{runs.median() / 60:>12.0f} min{r['predicted_runtime_s'] / 60:>8.0f} min"
            f"{r['slurm_time']:>10}{r['history_user_kill_rate']:>16.1%}"
        )

    common = ["--history", str(out), "--procs", "16", "--request", "08:00:00", "--max-procs", "256"]
    print("\n$ tupuq recommend --history demo_sacct.txt --user user01 --procs 16 --request 08:00:00")
    main(["recommend", "--user", "user01", *common])
    print("\n$ tupuq recommend ... --user newcomer --json")
    main(["recommend", "--user", "newcomer", *common, "--json"])
