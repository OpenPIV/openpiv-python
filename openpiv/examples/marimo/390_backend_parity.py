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
    _t0 = time.perf_counter()
    _r = windef.PIVProcessor(windef.Settings(num_iterations=1, backend=backend.value)).process(a_img, b_img)
    elapsed = time.perf_counter() - _t0
    result = _r
    return elapsed, result



@app.cell
def _(mo, np, elapsed, result):
    _x, _y, _u, _v, _f = result
    mo.md(f"Elapsed **{elapsed:.3f} s**; median displacement `u={np.median(_u):.2f} px`, `v={np.median(_v):.2f} px` (expected `3, -2`).")
    return

@app.cell
def _(np, result):
    _x, _y, _u, _v, _f = result
    assert np.allclose([np.median(_u), np.median(_v)], [3, -2], atol=0.15)
    return


if __name__ == "__main__":
    app.run()
