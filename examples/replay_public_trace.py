"""Compare calibrators on a public trace, open loop and closed loop.

Run: ``python examples/replay_public_trace.py [TRACE]`` (default SDSC-SP2).
The trace is downloaded and verified on first use.
"""

from __future__ import annotations

import sys

import tupuq as tq

name = sys.argv[1] if len(sys.argv) > 1 else "SDSC-SP2"
alpha = 0.05

trace = tq.load(name)
print(trace.summary(), "\n")

# 1. Leakage-safe predictions: a job's runtime is used only after it ended.
yhat = tq.predict_online(trace, tq.make_predictor("last2"))

# 2. Shadow-mode replay: each calibrator sees outcomes when they would arrive.
res = tq.replay(
    trace,
    yhat,
    {
        "x2": tq.FixedFactor(2.0),
        "static": tq.StaticConformal(alpha),
        "rolling": tq.RollingConformal(alpha),
        "aci": tq.DelayedACI(alpha),
        "tracker": tq.QuantileTracker(alpha, eta=0.05),
        "user-tracker": tq.GroupQuantileTracker(alpha, eta=0.05, eta_group=0.1),
    },
)
cols = ["kill_rate", "worst_window", "user_p90", "reserved_vs_request"]
print(res.table()[cols].round(4), "\n")
print(f"Proposition 1: tracker kill rate <= {alpha} + {res.bound('tracker', 0.05):.4f}\n")

# 3. Closed loop: enforce the limits under FCFS + EASY backfilling.
for policy in [tq.RequestPolicy(), tq.AdvisorPolicy(tq.make_predictor("last2"), tq.QuantileTracker(0.01))]:
    m = tq.simulate(trace, policy, mode="enforce").metrics()
    print(f"{m['policy']:<16} kills {m['kill_rate']:.2%}  mean wait {m['mean_wait_h']:.2f} h  mean bounded slowdown {m['mean_bsld']:.1f}")
