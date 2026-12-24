"""Measure translation accuracy, throughput and peak RSS in fresh processes.

Run with uv run python benchmarks/benchmark_image_sizes.py --pairs 3
The simple workload uses 32-pixel nonoverlapping windows. It measures a
single pass, including signal-to-noise, without reading images from disk.
"""

import argparse
import statistics
import subprocess
import sys
import time
from importlib.util import find_spec


def measure(size, backend, pairs):
    import numpy as np
    from openpiv.pyprocess import extended_search_area_piv

    rng = np.random.default_rng(394)
    times, errors = [], []
    for number in range(pairs):
        a = rng.integers(0, 256, (size, size), dtype=np.uint8)
        shift = (number % 3 + 1, 3)
        b = np.roll(a, shift, axis=(0, 1))
        start = time.perf_counter()
        u, v, _ = extended_search_area_piv(a, b, window_size=32, backend=backend)
        times.append(time.perf_counter() - start)
        errors.append(np.mean((u - shift[1]) ** 2 + (v - shift[0]) ** 2))
    peak = "unavailable"
    if sys.platform in ("darwin", "linux"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = f"{rss / (1024**2 if sys.platform == 'darwin' else 1024):.1f}"
    seconds = statistics.median(times)
    rmse = np.sqrt(np.mean(errors))
    print(
        f"{size},{backend},{pairs},{seconds:.5f},{u.size / seconds:.0f},{peak},{rmse:.5f}",
        flush=True,
    )
    if not np.isfinite(rmse) or rmse > 0.1:
        raise ValueError("Translation error exceeded 0.1 pixels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 1024, 2048, 4096])
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--worker", choices=["scipy", "rust"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pairs < 1 or min(args.sizes) < 32:
        parser.error(
            "Use at least one pair and image dimensions of at least 32 pixels."
        )
    if args.worker:
        measure(args.sizes[0], args.worker, args.pairs)
    else:
        print(
            "size,engine,pairs,median_seconds,vectors_per_second,peak_rss_MiB,rmse_px",
            flush=True,
        )
        engines = ["scipy"]
        if find_spec("openpiv_rust") is not None:
            engines.append("rust")
        for size in args.sizes:
            for engine in engines:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        engine,
                        "--sizes",
                        str(size),
                        "--pairs",
                        str(args.pairs),
                    ],
                    check=True,
                )
