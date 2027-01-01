"""Measure ruled-domain construction/work counting outside correctness tests.

Run `python benchmarks/ruled_domains.py` after installing the package.
Report timings rather than passing or failing on host latency.
"""

from statistics import median
from time import perf_counter

from deinsum import lu, trmm


def main():
    """Measure the same domain family at small and very large extents."""
    for label, declare, expected in (
        ("triangular product", lambda n: trmm(n,n), lambda n: n*n*(n+1)//2),
        ("trailing-square update", lu, lambda n: n*(n-1)*(2*n-1)//6),
    ):
        for n in (4, 1000, 10**6):
            seconds = []
            for _ in range(5):
                start = perf_counter()
                p = declare(n)
                assert p.work == expected(n)
                seconds.append(perf_counter()-start)
            print(f"{label:24} N={n:7}: median {1000*median(seconds):8.2f} ms, "
                  f"range {1000*min(seconds):.2f}–{1000*max(seconds):.2f} ms")


if __name__ == "__main__":
    main()
