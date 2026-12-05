"""Windef multi-pass benchmark: SciPy vs Rust backend.

Verifies (a) end-to-end speedup of ``windef.simple_multipass`` /
``windef.multipass_img_deform`` with ``backend="rust"`` vs ``backend="scipy"``
and (b) numerical parity, plus a micro-benchmark of ``windef.deform_windows``.

This satisfies the Workstream 3 acceptance gate in ``PLAN.md``
("``benchmark_windef.py`` shows significant end-to-end speedup").

Usage:
    python benchmarks/benchmark_windef.py [--image-size 256] [--repeats 5]
"""

import argparse
import time

import numpy as np

from openpiv import windef
from openpiv.settings import PIVSettings
from openpiv.test import test_process

try:
    import openpiv_rust  # noqa: F401

    HAS_RUST = True
except ImportError:
    HAS_RUST = False


def _make_settings(backend: str, num_iterations: int) -> PIVSettings:
    s = PIVSettings()
    # one window size + overlap per pass; coarse-to-fine
    base = [64, 32, 16, 16]
    sizes = [base[i % len(base)] for i in range(num_iterations)]
    s.windowsizes = tuple(sizes)
    s.overlap = tuple(w // 2 for w in sizes)
    s.num_iterations = num_iterations
    s.backend = backend
    s.sig2noise_validate = False
    s.show_all_plots = False
    s.show_plot = False
    return s


def _time(fn, repeats: int) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def benchmark_multipass(image_size: int, repeats: int, num_iterations: int) -> None:
    print("=" * 65)
    print(f" MULTI-PASS WINDEF  ({num_iterations} passes, {image_size}px image)")
    print("=" * 65)
    frame_a, frame_b = test_process.create_pair(image_size=image_size)

    results = {}
    for backend in ("scipy", "rust"):
        if backend == "rust" and not HAS_RUST:
            print(f"  backend={backend:6s}  SKIPPED (openpiv_rust not installed)")
            continue
        s = _make_settings(backend, num_iterations)
        out = windef.simple_multipass(frame_a, frame_b, s)
        dt = _time(lambda: windef.simple_multipass(frame_a, frame_b, s), repeats)
        results[backend] = (dt, out)
        print(f"  backend={backend:6s}  {dt * 1000:8.2f} ms")

    if "scipy" in results and "rust" in results:
        t_scipy, out_scipy = results["scipy"]
        t_rust, out_rust = results["rust"]
        print(f"\n  speedup rust vs scipy: {t_scipy / t_rust:.2f}x")
        # numerical parity (grids must match; displacements within tolerance)
        np.testing.assert_array_equal(out_scipy[0], out_rust[0])
        np.testing.assert_array_equal(out_scipy[1], out_rust[1])
        diff_u = np.nanmax(np.abs(np.asarray(out_scipy[2]) - np.asarray(out_rust[2])))
        diff_v = np.nanmax(np.abs(np.asarray(out_scipy[3]) - np.asarray(out_rust[3])))
        print(f"  parity: max|du|={diff_u:.3e}  max|dv|={diff_v:.3e}")
        assert diff_u < 1e-3 and diff_v < 1e-3, "Rust/scipy parity check failed"


def benchmark_deform_windows(image_size: int, repeats: int) -> None:
    print("\n" + "=" * 65)
    print(f" IMAGE DEFORMATION micro-benchmark ({image_size}px image)")
    print("=" * 65)
    rng = np.random.default_rng(42)
    frame = rng.uniform(0, 255, size=(image_size, image_size)).astype(np.float32)
    side = np.linspace(8, image_size - 8, 8)
    x, y = np.meshgrid(side, side, indexing="xy")
    u = rng.normal(0, 2, size=x.shape)
    v = rng.normal(0, 2, size=x.shape)

    for order in (1, 3):
        results = {}
        for backend in ("scipy", "rust"):
            if backend == "rust" and not HAS_RUST:
                continue
            dt = _time(
                lambda b=backend, o=order: windef.deform_windows(
                    frame, x, y, u, v, interpolation_order=o, backend=b
                ),
                repeats,
            )
            results[backend] = dt
            print(f"  order={order} backend={backend:6s}  {dt * 1000:8.2f} ms")
        if "scipy" in results and "rust" in results:
            print(f"  order={order} speedup rust vs scipy: {results['scipy'] / results['rust']:.2f}x")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--num-iterations", type=int, default=3)
    args = p.parse_args()

    print(f"openpiv_rust available: {HAS_RUST}")
    benchmark_multipass(args.image_size, args.repeats, args.num_iterations)
    benchmark_deform_windows(args.image_size, args.repeats)


if __name__ == "__main__":
    main()
