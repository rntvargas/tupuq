import math

import numpy as np
import pytest

from tupuq import clean_trace, parse_slurm_duration, read_sacct, read_swf

from conftest import make_trace

SWF = """; Version: 2.2
; MaxProcs: 16
; UnixStartTime: 1000000000
; TimeZone: -18000
    1   0   10  100  4  -1 -1  4  600 -1 1 1 1 -1 1 1 -1 -1
    2   5    0   50  2  -1 -1  -1 300 -1 1 2 1 -1 1 1 -1 -1
    3  10    0    0  2  -1 -1  2  300 -1 5 2 1 -1 1 1 -1 -1
    4  20    0  700  2  -1 -1  2  600 -1 1 1 1 -1 1 1 -1 -1
    5  30    0 5000  2  -1 -1  2  600 -1 1 3 1 -1 1 1 -1 -1
    6  40    0  100 32  -1 -1 32  600 -1 1 3 1 -1 1 1 -1 -1
    7  50    0  100  2  -1 -1  2   -1 -1 1 3 1 -1 1 1 -1 -1
"""


def test_read_swf_and_cleaning(tmp_path):
    path = tmp_path / "toy.swf"
    path.write_text(SWF)
    tr = read_swf(path)
    assert tr.max_procs == 16
    assert tr.epoch_offset == 1000000000 - 18000
    report = tr.meta["cleaning"]
    assert report["short_runtime"] == 1  # job 3
    assert report["no_request"] == 1  # job 7
    assert report["too_wide"] == 1  # job 6
    assert report["request_not_enforced"] == 1  # job 5 ran 5000 s on a 600 s limit
    assert report["clipped_overrun"] == 1  # job 4 ran 700 s on 600 s: within tolerance + grace
    assert list(tr.jobs["job_id"]) == [1, 2, 4]
    assert tr.jobs.loc[tr.jobs.job_id == 4, "runtime"].item() == 600
    assert tr.jobs.loc[tr.jobs.job_id == 2, "procs"].item() == 2  # falls back to allocated procs


def test_read_swf_gzip(tmp_path):
    import gzip

    path = tmp_path / "toy.swf.gz"
    path.write_bytes(gzip.compress(SWF.encode()))
    tr = read_swf(path, clean=False)
    assert len(tr) == 7 and tr.name == "toy"


@pytest.mark.parametrize(
    "text, seconds",
    [("01:00:00", 3600), ("1-02:03:04", 93784), ("30:00", 1800), ("45", 2700), ("2-12", 216000), ("00:00:30", 30)],
)
def test_parse_slurm_duration(text, seconds):
    assert parse_slurm_duration(text) == seconds


@pytest.mark.parametrize("text", ["UNLIMITED", "Partition_Limit", "", "garbage"])
def test_parse_slurm_duration_missing(text):
    assert math.isnan(parse_slurm_duration(text))


def test_read_sacct(tmp_path):
    lines = [
        "JobID|User|Partition|Submit|Start|End|Elapsed|Timelimit|NCPUS|State",
        "100|ana|cpu|2026-01-01T00:00:00|2026-01-01T00:10:00|2026-01-01T00:40:00|00:30:00|02:00:00|8|COMPLETED",
        "100.batch|ana|cpu|2026-01-01T00:00:00|2026-01-01T00:10:00|2026-01-01T00:40:00|00:30:00||8|COMPLETED",
        "101|luis|gpu|2026-01-01T01:00:00|2026-01-01T01:00:00|2026-01-01T02:00:00|01:00:00|01:00:00|16|TIMEOUT",
        "102|ana|cpu|2026-01-01T02:00:00|Unknown|Unknown|00:00:00|01:00:00|8|PENDING",
    ]
    path = tmp_path / "jobs.txt"
    path.write_text("\n".join(lines) + "\n")
    tr = read_sacct(path, max_procs=64)
    assert len(tr) == 2
    first = tr.jobs.iloc[0]
    assert (first.submit, first.wait, first.runtime, first.request, first.procs, first.user) == (0.0, 600.0, 1800.0, 7200.0, 8, "ana")
    assert tr.jobs.iloc[1].runtime == tr.jobs.iloc[1].request  # TIMEOUT hit its limit


def test_trace_requires_columns():
    import pandas as pd

    from tupuq import Trace

    with pytest.raises(ValueError):
        Trace(pd.DataFrame({"submit": [0.0]}))


def test_subset_and_summary():
    tr = make_trace([(0, 0, 10, 100, 1, 1), (86400, 0, 20, 100, 1, 2), (2 * 86400, 0, 50, 100, 2, 1)])
    sub = tr.subset(start_day=1)
    assert len(sub) == 2 and sub.jobs["submit"].iloc[0] == 0.0
    assert sub.epoch_offset == 86400.0
    s = tr.summary()
    assert s["jobs"] == 3 and s["users"] == 2
    assert s["median_utilization"] == pytest.approx(0.2)


def test_clean_trace_keeps_valid_jobs():
    tr = make_trace([(0, 0, 10, 100, 1, 1), (1, 0, 0, 100, 1, 1)])
    out = clean_trace(tr)
    assert len(out) == 1
    assert np.all(out.array("runtime") <= out.array("request"))
