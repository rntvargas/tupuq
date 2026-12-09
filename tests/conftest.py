import numpy as np
import pandas as pd
import pytest

from tupuq import Trace, synthetic_trace


def make_trace(rows, max_procs=8, name="t"):
    """rows: (submit, wait, runtime, request, procs, user)."""
    df = pd.DataFrame(rows, columns=["submit", "wait", "runtime", "request", "procs", "user"])
    return Trace(df, name=name, max_procs=max_procs)


@pytest.fixture(scope="session")
def small_synthetic():
    return synthetic_trace(3000, n_users=30, max_procs=64, drift_at=0.5, seed=3)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
