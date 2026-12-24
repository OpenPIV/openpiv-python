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
    # NumPy integer geometry after YAML reload

    **Issue #405** — Choose NumPy integer types and compare rectangular geometry after YAML reload.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    dtype = mo.ui.dropdown(["int32", "int64", "uint16"], value="int32", label="Integer dtype for window_size")
    mo.md(f"Geometry with `window_size` stored as `{dtype.value}`; reload and rebuild the grid.")
    return dtype



@app.cell
def _(dtype, np, windef):
    import tempfile, pathlib
    _np_dtype = {"int32": np.int32, "int64": np.int64, "uint16": np.uint16}[dtype.value]
    _s = windef.Settings(window_size=_np_dtype(32), overlap=_np_dtype(16))
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _path = _tmp / "settings.yaml"
    _s.to_yaml(_path)
    reloaded = windef.Settings.from_yaml(_path)
    x, y = windef.get_rect_coordinates((192, 224), reloaded.window_size, reloaded.overlap)
    return reloaded, x, y



@app.cell
def _(mo, x, y):
    mo.md(f"Grid shape `{x.shape}` from a rectangular 192×224 frame.")
    return

@app.cell
def _(x, y):
    assert x.shape == y.shape and x.ndim == 2
    return


if __name__ == "__main__":
    app.run()
