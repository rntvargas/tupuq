import json

import pytest

from tupuq import synthetic_trace
from tupuq.advisor import format_slurm_time
from tupuq.cli import main


@pytest.fixture(scope="module")
def swf_file(tmp_path_factory):
    tr = synthetic_trace(1500, n_users=15, max_procs=32, seed=9)
    path = tmp_path_factory.mktemp("cli") / "synthetic.swf"
    lines = ["; MaxProcs: 32"]
    for r in tr.jobs.itertuples():
        lines.append(
            f"{r.job_id} {int(r.submit)} {int(r.wait)} {int(r.runtime)} {r.procs} -1 -1 {r.procs} {int(r.request)} -1 1 {r.user} 1 -1 1 1 -1 -1"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def test_summary(swf_file, capsys):
    assert main(["summary", str(swf_file)]) == 0
    assert "median_utilization" in capsys.readouterr().out


def test_replay_writes_tables(swf_file, tmp_path, capsys):
    out, limits = tmp_path / "m.csv", tmp_path / "l.csv"
    rc = main(["replay", str(swf_file), "--predictor", "last2", "--calibrators", "tracker,static", "--oracle", "--out", str(out), "--limits", str(limits)])
    assert rc == 0
    assert out.exists() and limits.exists()
    assert "rolling-oracle" in capsys.readouterr().out


def test_simulate(swf_file, capsys):
    assert main(["simulate", str(swf_file), "--predictor", "last2", "--policies", "request,tracker", "--alpha", "0.1"]) == 0
    assert "mean_bsld" in capsys.readouterr().out


def test_recommend_json(swf_file, capsys):
    rc = main(["recommend", "--history", str(swf_file), "--user", "3", "--request", "02:00:00", "--procs", "4", "--predictor", "last2", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["limit_s"] <= 7200 and out["known_user"] is True


@pytest.mark.parametrize("seconds, text", [(59, "00:01:00"), (3600, "01:00:00"), (90061, "1-01:02:00")])
def test_format_slurm_time(seconds, text):
    assert format_slurm_time(seconds) == text
