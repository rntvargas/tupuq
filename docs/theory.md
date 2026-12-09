# Why the kill rate stays on target

This note states and proves the guarantee behind Tupuq's quantile tracker
(Proposition 1 of the paper) and explains what it does and does not cover.

## Setting

Jobs `j = 1, 2, …` are advised in submission order. For job `j` with request
`r_j` the predictor gives `ŷ_j`, clipped to `[m, r_j]`, where `m` is the
smallest limit Tupuq will advise (`min_limit`, 60 s by default). The
calibrator gives an offset `q_j` and the advised limit is

    L_j = min(r_j, max(m, ŷ_j · exp(q_j))).

The job is killed (`err_j = 1`) if its runtime `R_j` exceeds `L_j`. Its score
is `s_j = log(R_j / ŷ_j)`; without the cap and the floor, `err_j = 1` exactly
when `s_j > q_j`.

**Feedback.** The outcome of job `j` becomes known when the job ends or
reaches its limit, at `S_j + min(R_j, L_j)` where `S_j` is its start. The
delay therefore depends on the queue and on the outcome itself: long jobs and
jobs that wait report late, and a killed job reveals only that `R_j > L_j`,
not `R_j`.

**Tracker.** When `err_j` arrives, `q ← q + η (err_j − α)`. Decisions use the
current `q`. A warm start sets limits to requests until `warmup` outcomes have
arrived and then starts from their conformal quantile `q_1`. Only the jobs
advised after the warm start are *tracked*.

## Proposition 1

Let `T` tracked decisions start from `q_1`, and let `K` be the largest number of
tracked decisions awaiting feedback at any time. If every score satisfies
`s_j ≤ B`, then

    (1/T) Σ_j err_j  ≤  α + (B − q_1)⁺ / (η T) + (1 − α)(K + 1) / T.

If, in addition, every score satisfies `s_j ≥ −B` and no limit is raised to
the floor `m`, then

    (1/T) Σ_j err_j  ≥  α − (q_1 + B)⁺ / (η T) − α (K + 1) / T.

Both hold for every sequence of scores (no exchangeability or stationarity is
assumed), every delay and every order in which outcomes arrive. With
`|q_1| ≤ B` they give `|mean err − α| ≤ (2B/η + K + 1) / T`.

A valid `B` is known in advance: predictions are at least `m` and runtimes at
most the largest request `r_max`, so `s_j ≤ log(r_max / m)`. For a 72-hour
maximum and `m = 60 s`, `B ≈ 8.4`.

## Proof

Write `x` for the tracker's offset as outcomes arrive. Every tracked decision
adds `η (err_j − α)` exactly once, so after all outcomes have arrived

    x_end = q_1 + η Σ_j (err_j − α),   i.e.   (1/T) Σ_j (err_j − α) = (x_end − q_1) / (η T).      (1)

If a run stops before every outcome has arrived, `x_end` is the offset after
delivering the missing ones; the argument below covers that offset too.

*Upper bound.* Let `M = max(q_1, B)`. We show that `x ≤ M + η(1 − α)(K + 1)` at
all times. Take a time at which `x > M`, and let `τ` be the last outcome
before it at which `x` went from at most `M` to above `M` (it exists because
`x` starts at `q_1 ≤ M` and changes only when outcomes arrive). Just after
`τ`, `x ≤ M + η(1 − α)`. Between `τ` and the time considered, `x > M`, so every
decision made in that interval used `q_j > M ≥ B ≥ s_j`, that is
`ŷ_j exp(q_j) > R_j`; the cap `r_j` is at least `R_j` and the floor only raises
the limit, so `L_j ≥ R_j` and `err_j = 0`: its outcome lowers `x`. The offset can
therefore rise after `τ` only through decisions made before `τ` whose outcome
arrives after `τ`. These were awaiting feedback just after `τ`, so there are
at most `K` of them, each adding at most `η(1 − α)`. Hence
`x ≤ M + η(1 − α)(K + 1)`, and (1) gives

    (1/T) Σ_j (err_j − α) ≤ (M − q_1 + η(1 − α)(K + 1)) / (η T) = (B − q_1)⁺/(η T) + (1 − α)(K + 1)/T.

*Lower bound.* Symmetrically, let `M' = min(q_1, −B)`. While `x < M'`, every
decision used `q_j < −B ≤ s_j`, so `ŷ_j exp(q_j) < R_j`; with no floor,
`L_j ≤ ŷ_j exp(q_j) < R_j` and `err_j = 1`: its outcome raises `x`. Decreases
come only from at most `K` decisions pending at the crossing, each removing
`η α`, so `x ≥ M' − η α (K + 1)`, and (1) gives the lower bound. ∎

## Remarks

* **The delay term is real.** If outcomes are held back while the offset is
  too low, up to `K` decisions are made before the tracker can react; the test
  `test_tracker_bound_is_attained_by_worst_case_delays` builds such a case.
  `ReplayResult.bound(name, eta)` reports the right-hand side of the upper
  bound for a replay, using the observed `q_1` and `K`.
* **The floor only helps.** Jobs shorter than `m` cannot be killed. This can
  lower the kill rate, so it affects only the lower bound.
* **Killed jobs need no runtime.** The tracker uses `err_j`, which is known
  when a job is killed, so censoring does not bias it. Calibrators that need
  `s_j` (rolling split conformal, ACI's score window) must wait until jobs
  complete. In closed loop a killed job reveals only `R_j > L_j`; the
  simulator then gives them the conservative score `log(r_j / ŷ_j)`, which is
  at least `s_j` because `R_j ≤ r_j`.
* **Scope.** The guarantee is about the long-run fraction of tracked jobs that
  are killed. It does not bound the kill rate of each user or of each time
  window. The `user-tracker` calibrator gives each user with enough history
  their own tracker, so Proposition 1 applies to each such user separately
  (with that user's `K`), and the replay reports per-user and windowed kill
  rates so that these can be checked.
* **Closed loop.** In simulation and in production the delays depend on the
  schedule, which depends on earlier limits. The proposition still applies,
  because it holds for any delays; `K` is then the largest number of
  simulated jobs advised but not yet ended or killed. Killed jobs are
  resubmitted with their request and are not advised again.
* **What it is not.** The tracker does not promise that tighter limits shorten
  waits. Whether they do depends on the scheduler and the load; the closed-loop
  simulator exists to measure that.
