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
    dtype = mo.ui.dropdown(["int32", "int64", "uint16"], value="int32", label="Integer dtype for window/overlap")
    mo.md(f"Geometry with `windowsizes`/`overlap` stored as `{dtype.value}`; reload and rebuild the grid.")
    return dtype

@app.cell
def _(dtype, np, windef):
    import tempfile, pathlib
    _dtype = {"int32": np.int32, "int64": np.int64, "uint16": np.uint16}[dtype.value]
    _s = windef.Settings(windowsizes=((_dtype(32), _dtype(24)),), overlap=((_dtype(16), _dtype(12)),), num_iterations=1)
    _path = pathlib.Path(tempfile.mkdtemp()) / "settings.yaml"
    _s.to_yaml(_path)
    reloaded = windef.Settings.from_yaml(_path)
    return reloaded

@app.cell
def _(mo, reloaded):
    mo.md(f"Reloaded `windowsizes={reloaded.windowsizes}`, `overlap={reloaded.overlap}` (native ints after YAML).")
    return

@app.cell
def _(np, reloaded):
    from openpiv.pyprocess import get_rect_coordinates
    x, y = get_rect_coordinates((192, 224), reloaded.windowsizes[0], reloaded.overlap[0])
    assert reloaded.windowsizes == ((32, 24),) and reloaded.overlap == ((16, 12),)
    assert all(type(v) is int for pair in reloaded.windowsizes for v in pair)
    assert len(x) == len(y) and len(x) > 0
    return

if __name__ == "__main__":
    app.run()
