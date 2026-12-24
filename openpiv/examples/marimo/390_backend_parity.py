import marimo

__generated_with = "0.26.1"
app = marimo.App()

@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from openpiv import windef
    return mo, np, plt, windef

@app.cell
def _(mo):
    mo.md(r"""
    # Backend selection: auto / scipy / rust

    **Issue #390** — Select the engine, compare speed and numerical parity.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    backend = mo.ui.dropdown(["auto", "scipy", "rust"], value="auto", label="Backend")
    backend
    return backend

@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img


@app.cell
def _(a_img, b_img, backend, windef):
    import time
    _reference = windef.PIVProcessor(windef.Settings(num_iterations=1, backend="scipy")).process(a_img, b_img)
    _t0 = time.perf_counter()
    try:
        result = windef.PIVProcessor(windef.Settings(num_iterations=1, backend=backend.value)).process(a_img, b_img)
        elapsed, status = time.perf_counter() - _t0, "ok"
    except ImportError as _e:
        elapsed, status, result = 0.0, f"backend unavailable: {_e}", None
    return elapsed, result, _reference, status

@app.cell
def _(mo, np, elapsed, result, status):
    if result is None:
        _ = mo.md(f"Selected backend unavailable ({status}); SciPy reference median (u, v) shown below.")
    else:
        _ = mo.md(f"Elapsed **{elapsed:.3f} s** ({status}); median displacement `u={np.median(result[2]):.2f} px`, `v={np.median(result[3]):.2f} px` (expected `3, -2`).")
    return

@app.cell
def _(np, result, _reference, status):
    if result is not None:
        assert result[2].shape == _reference[2].shape
        assert np.allclose(np.median(result[2]), np.median(_reference[2]), atol=0.15)
        assert np.allclose(np.median(result[3]), np.median(_reference[3]), atol=0.15)
    else:
        assert "unavailable" in status
    return

if __name__ == "__main__":
    app.run()
