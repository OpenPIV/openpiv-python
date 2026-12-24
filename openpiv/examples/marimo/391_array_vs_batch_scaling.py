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
    mo.md(f"Batch output divides by `scaling_factor={scaling.value}` and `dt=2`; array output stays in pixels.")
    return scaling

@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img


@app.cell
def _(a_img, b_img, np, scaling, windef):
    import pathlib, tempfile
    from imageio.v3 import imwrite
    _tmp = pathlib.Path(tempfile.mkdtemp())
    imwrite(_tmp / "a.png", a_img)
    imwrite(_tmp / "b.png", b_img)
    _s = windef.Settings(filepath_images=_tmp, frame_pattern_a="a.png", frame_pattern_b="b.png", save_path=_tmp / "out", windowsizes=(32,), overlap=(16,), num_iterations=1, dt=2, scaling_factor=int(scaling.value), backend="scipy")
    _out = windef.piv(_s)
    _batch = np.loadtxt(_out / "field_A0000.txt")
    result = windef.PIVProcessor(_s).process(a_img, b_img)
    return _batch, result

@app.cell
def _(mo, np, _batch, result):
    mo.md(f"Array median (u, v) = **({np.median(result[2]):.3f}, {np.median(result[3]):.3f}) px**; saved batch median = **({np.median(_batch[:, 2]):.4f}, {np.median(_batch[:, 3]):.4f}) px/time-unit/m**. Batch should equal array / dt / scaling_factor.")
    return

@app.cell
def _(np, _batch, result, scaling):
    assert np.allclose(np.median(_batch[:, 2]), np.median(result[2]) / 2 / int(scaling.value), atol=0.02)
    assert np.allclose(np.median(_batch[:, 3]), np.median(result[3]) / 2 / int(scaling.value), atol=0.02)
    return

if __name__ == "__main__":
    app.run()
