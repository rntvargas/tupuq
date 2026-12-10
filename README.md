# Tupuq

**Risk-controlled walltime limits for HPC batch jobs.**

[![CI](https://github.com/rntvargas/tupuq/actions/workflows/ci.yml/badge.svg)](https://github.com/rntvargas/tupuq/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25027866.svg)](https://doi.org/10.5281/zenodo.25027866)

Users of batch systems ask for far more time than their jobs use. Schedulers
plan around those requests, so inflated requests hide idle processors from
backfilling. A tighter limit helps only if the job still finishes: a job that
reaches its limit is killed and its work is lost. Tupuq turns any runtime
predictor into walltime limits whose **kill rate stays at a target** you
choose (say 5 %), with an online guarantee that holds even though a job's
outcome is known only when it ends or is killed.

Tupuq provides

* **readers** for Standard Workload Format traces, Slurm `sacct` exports and
  CSV files, with documented cleaning, and a registry of six public traces
  that are downloaded and checksum-verified on demand;
* **leakage-safe event-time replay**: predictors see a job's runtime only
  after it has ended, exactly as they would in production;
* **predictors**: the request, the mean of the user's last runtimes, a
  per-user ratio model and an online gradient-boosting model;
* **calibrators**: fixed factors, split and rolling conformal prediction,
  adaptive conformal inference with delayed feedback, and an online quantile
  tracker (global or per user) with a finite-sample guarantee under delayed,
  outcome-dependent feedback ([docs/theory.md](docs/theory.md));
* a **closed-loop simulator** (FCFS + EASY backfilling) in which limits are
  enforced (kills, lost work, resubmission) or only used as runtime estimates;
* a **command-line advisor** that recommends a Slurm `--time` for a new job
  from a site's own accounting history.

The name comes from the Quechua verb *tupuy*, "to measure".

## Installation

Tupuq needs Python 3.10 or newer.

```bash
pip install git+https://github.com/rntvargas/tupuq
# or, for development
git clone https://github.com/rntvargas/tupuq && cd tupuq
pip install -e ".[dev]"
```

## Quick start

```bash
tupuq fetch SDSC-SP2                        # download and verify a public trace
tupuq summary SDSC-SP2                      # jobs, users, load, share of jobs that hit their limit
tupuq replay SDSC-SP2 --alpha 0.05 --oracle # compare calibrators in shadow mode
tupuq simulate SDSC-SP2 --policies request,tracker --alpha 0.01 --mode enforce
```

`replay` prints, for each calibrator, the kill rate, the worst kill rate over
any 1000 consecutive jobs, the 90th percentile of per-user kill rates and the
processor-time reserved relative to the requests. `--limits FILE` writes the
advised limit of every job.

### Advising a limit from your own cluster's history

Export your Slurm accounting data and ask for a limit for a new job:

```bash
sacct -a -X --parsable2 -S 2026-01-01 -E now \
      --format=JobID,User,Partition,Submit,Start,End,Elapsed,Timelimit,NCPUS,State > jobs.txt
tupuq recommend --history jobs.txt --user alice --request 08:00:00 --procs 16 --alpha 0.05
```

For `user01` of the synthetic history written by
[examples/slurm_advisor.py](examples/slurm_advisor.py), this prints

```
--time=02:18:00
# predicted runtime 31.2 min; request 480.0 min; target kill rate 5%; kill rate over the history 4.76%
```

Tupuq replays the whole history in event time first, so the advice comes from
the state a live deployment would have reached, and the kill rate it reports
is the one the same advisor would have had. `--json` prints all details,
including that user's own kill rate. Users without history get their request,
since the default predictor falls back to it.

## Python API

```python
import tupuq as tq

trace = tq.load("SDSC-SP2")                     # cached in $TUPUQ_DATA or ~/.cache/tupuq
yhat = tq.predict_online(trace, tq.make_predictor("last2"))
res = tq.replay(trace, yhat, {
    "rolling": tq.RollingConformal(0.05),
    "tracker": tq.QuantileTracker(0.05, eta=0.05),
    "user-tracker": tq.GroupQuantileTracker(0.05, eta=0.05),
})
print(res.table())                              # kill rates, fairness, reserved time
print(res.bound("tracker", eta=0.05))           # Proposition 1 for this replay

policy = tq.AdvisorPolicy(tq.make_predictor("last2"), tq.QuantileTracker(0.01))
sim = tq.simulate(trace, policy, mode="enforce")
print(sim.metrics())                            # waits, bounded slowdown, kills, wasted work
```

New predictors subclass `tupuq.Predictor` and implement
`predict(j, t, hist, user, request, features)`; `hist` holds only jobs that
have finished by time `t`. New calibrators subclass `tupuq.Calibrator` and
implement `_threshold(group)` and `_update(score, err, group, q_used, tag)`.
Both plug into `replay`, `simulate` and `recommend` unchanged.

## Calibrators

| name | what it does | outcome needed |
|------|--------------|----------------|
| `none` | the prediction is the limit | — |
| `x2`, `x3` (`FixedFactor`) | prediction times a constant | — |
| `static` | split conformal on the first 2000 outcomes, then frozen | runtime |
| `rolling` | split conformal on the last 2000 completed jobs | runtime |
| `rolling-oracle` | same, but sees each runtime at submission (diagnostic, not deployable) | — |
| `aci` | adaptive conformal inference, updated as outcomes arrive | runtime |
| `tracker` | online quantile tracking, `q ← q + η (err − α)` | killed or not |
| `user-tracker` | one tracker per user with enough history, global otherwise | killed or not |

The trackers need only whether a job was killed, which is known as soon as it
reaches its limit; the others need the runtime, which is known only when the
job completes.

## What to expect

On four public traces (SDSC-SP2, CTC-SP2, HPC2N, SDSC-BLUE) with a 5 % target,
the quantile tracker killed 4.96–5.07 % of jobs, while split conformal
calibration fitted once reached up to 7.7 % (SDSC-BLUE) and rolling conformal
up to 6.2 % (HPC2N). The tracker
controls the long-run rate; short stretches can still be worse, for example
during bursts of near-identical jobs.

In closed-loop simulation of the same traces, enforcing the calibrated limits
did not shorten waits (killed jobs lose their work and queue again), but using
them only as backfilling estimates did. Run `tupuq simulate` on your own
workload before enforcing tighter limits.

## Data

`tupuq fetch` downloads traces of the
[Parallel Workloads Archive](https://www.cs.huji.ac.il/labs/parallel/workload/)
(Feitelson, Tsafrir and Krakov, *J. Parallel Distrib. Comput.* 74(10), 2014),
from the archive or from a public mirror, and checks their SHA-256 digests.
Registered traces: SDSC-SP2, CTC-SP2, HPC2N, SDSC-BLUE, ANL-Intrepid and RICC.
If you publish results obtained with them, please acknowledge the archive and
the providers of each log as requested on the log's page in the archive.

Cleaning (`tupuq.clean_trace`) drops records with runtime under 1 s, no
request, no processors, unknown wait or more processors than the machine, and
jobs that ran more than 5 % plus 5 minutes past their request (the request was
evidently not enforced); smaller overruns are clipped to the request. The
counts are kept in `trace.meta["cleaning"]`.

## Reproducing the paper

```bash
pip install -e ".[dev]"
python paper/run_experiments.py all     # about 20 minutes on 8 cores; writes paper/results/
python paper/make_figures.py            # writes paper/figures/
```

## Tests

```bash
pytest
```

The tests cover trace parsing and cleaning, the absence of information
leakage in replay, the coverage of each calibrator, Proposition 1 under
adversarial delays, and the equivalence of the optimized simulator with a
direct implementation of EASY backfilling.

## Citing

If you use Tupuq, please cite it using the metadata in
[CITATION.cff](CITATION.cff). The archived release is
[doi:10.5281/zenodo.25027866](https://doi.org/10.5281/zenodo.25027866).

## License

MIT. See [LICENSE](LICENSE).
