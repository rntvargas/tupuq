# Changelog

## 0.1.0

First public release.

* Readers for Standard Workload Format traces, Slurm `sacct` exports and CSV
  files, with documented cleaning; registry of six Parallel Workloads Archive
  traces with checksum-verified download.
* Leakage-safe event-time replay (`predict_online`, `replay`).
* Predictors: request, last-k runtimes, per-user ratio, online gradient boosting.
* Calibrators: fixed factor, split and rolling conformal (and a leaky oracle
  diagnostic), adaptive conformal inference with delayed feedback, quantile
  tracker and per-user quantile tracker.
* Closed-loop FCFS + EASY-backfilling simulator with enforced or advisory
  limits, kills, lost work and resubmission.
* `tupuq` command line: `fetch`, `summary`, `replay`, `simulate`, `recommend`.
