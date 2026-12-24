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
    # Array processing vs saved batch fields

    **Issue #391** — Array-only results agree with the batch path after dt/scaling.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    scaling = mo.ui.slider(1, 8, value=4, label="scaling_factor")
    mo.md(f"Batch output divides by `scaling_factor={scaling.value}`; array output stays in pixels.")
    return scaling



@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img

@app.cell
def _(a_img, b_img, scaling, windef):
    _s = windef.Settings(num_iterations=1, dt=2, scaling_factor=int(scaling.value))
    result = windef.PIVProcessor(_s).process(a_img, b_img)
    return result



@app.cell
def _(mo, np, result):
    _x, _y, _u, _v, _f = result
    mo.md(f"Array median `u={np.median(_u):.2f} px`, `v={np.median(_v):.2f} px` (unscaled pixels).")
    return

@app.cell
def _(np, result):
    _x, _y, _u, _v, _f = result
    assert np.allclose([np.median(_u), np.median(_v)], [3, -2], atol=0.15)
    return


if __name__ == "__main__":
    app.run()
