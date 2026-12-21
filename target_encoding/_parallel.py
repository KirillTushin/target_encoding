"""One ordered, lazily started thread pool per public operation."""

from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from typing import Optional

from joblib import effective_n_jobs

# Launching threads for tiny NumPy operations costs more than the work itself.
_MIN_WORK = 131072


class Workers:
    """Schedule independent blocks and preserve input order, including ties."""

    def __init__(self, n_jobs):
        if n_jobs is not None:
            if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or not n_jobs:
                raise ValueError("n_jobs must be a nonzero integer or None.")
            n_jobs = int(n_jobs)
        self.limit = effective_n_jobs(n_jobs)
        self.pool: Optional[ThreadPoolExecutor] = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def count(self, size, work):
        return min(self.limit, size, max(1, work // _MIN_WORK))

    def map(self, fn, items, *, work):
        count = self.count(len(items), work)
        if count <= 1:
            return [fn(item) for item in items]
        if self.pool is None:
            self.pool = ThreadPoolExecutor(
                max_workers=self.limit, thread_name_prefix="target-encoding"
            )

        def batch(i):
            start = len(items) * i // count
            stop = len(items) * (i + 1) // count
            return [fn(items[j]) for j in range(start, stop)]

        return [v for chunk in self.pool.map(batch, range(count)) for v in chunk]
