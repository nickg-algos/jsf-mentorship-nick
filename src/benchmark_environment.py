"""
benchmark_environment.py
Three timings that catch a badly linked numerical stack.
Run from anywhere: uv run src/benchmark_environment.py
"""
import time
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

def timed(label, function, repeats=3):
    best = min(timeit(function) for _ in range(repeats))
    print(f"{label:<34}{best * 1000:9.1f} ms")
    return best
def timeit(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start

# 1. Pure Python loop: the slow reference point

values = rng.normal(size=1_000_000).tolist()
def loop_sum():
    total = 0.0
    for v in values:
        total += v * v  
    return total

timed("python loop, sum of 1e6 squares", loop_sum)

# 2. numpy vectorised: tens to a hundred times faster than the loop
array = np.asarray(values)
timed("numpy, sum of 1e6 squares", lambda: float((array * array).sum()))

# 3. Matrix product: exercises the linear algebra library numpy links to
a = rng.normal(size=(1000, 1000))
timed("numpy, 1000 x 1000 matrix product", lambda: a @ a)

# 4. pandas groupby: a million rows, a thousand groups
frame = pd.DataFrame({"group": rng.integers(0, 1000, 1_000_000),
"value": rng.normal(size=1_000_000)})
timed("pandas, groupby mean 1e6 rows",
    lambda: frame.groupby("group")["value"].mean())