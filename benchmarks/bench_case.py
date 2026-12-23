"""Benchmark case for pit_leak_check: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import feature_leak_check as tool

SIZES = {"small": 200, "large": 2000}


def make(n, rng):
    x = rng.normal(0, 1, (n, 3))

    def pipeline(d):
        out = np.empty_like(d)
        out[0] = d[0]
        for i in range(1, len(d)):
            out[i] = 0.9 * out[i - 1] + 0.1 * d[i]
        return out
    return lambda: tool.check(pipeline, x, origins=20)
