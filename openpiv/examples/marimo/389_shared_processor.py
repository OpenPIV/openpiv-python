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
    # One shared PIVProcessor, one or many passes

    **Issue #389** — Reuse a single processor object across pass counts against known motion.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    passes = mo.ui.slider(1, 3, value=2, label="Passes (num_iterations)")
    backend = mo.ui.dropdown(["auto", "scipy", "rust"], value="auto", label="Backend")
    mo.hstack([passes, backend])
    return backend, passes



@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img

@app.cell
def _(a_img, b_img, backend, passes, windef):
    _settings = windef.Settings(num_iterations=int(passes.value), backend=backend.value)
    result = windef.PIVProcessor(_settings).process(a_img, b_img)
    return result



@app.cell
def _(mo, np, result, shift):
    _x, _y, _u, _v, _flags = result
    _med = [float(np.median(_u)), float(np.median(_v))]
    mo.md(f"Median measured displacement (u, v) = **{_med} px**; expected `(u, v) = ({shift[1]}, {-shift[0]}) px` (v is y-upward). Grid: {_u.shape}.")
    return

@app.cell
def _(np, result, shift):
    _x, _y, _u, _v, _flags = result
    assert _u.shape == _v.shape
    assert np.allclose([np.median(_u), np.median(_v)], [shift[1], -shift[0]], atol=0.15), "median displacement does not match known shift"
    return


if __name__ == "__main__":
    app.run()
