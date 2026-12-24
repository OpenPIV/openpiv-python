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
    # YAML settings round-trip

    **Issue #293** — Edit settings, save to YAML, reload, and reproduce the same result.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    dt = mo.ui.slider(0.5, 4.0, value=2.0, step=0.5, label="dt")
    mo.md(f"Save settings with `dt={dt.value}` to a YAML sidecar, reload, and compare.")
    return dt



@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img

@app.cell
def _(dt, windef):
    import tempfile, pathlib
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _s = windef.Settings(num_iterations=1, dt=float(dt.value))
    _path = _tmp / "settings.yaml"
    _s.to_yaml(_path)
    reloaded = windef.Settings.from_yaml(_path)
    return reloaded



@app.cell
def _(mo, reloaded):
    mo.md(f"Reloaded `dt={reloaded.dt}`, `num_iterations={reloaded.num_iterations}` from the YAML file.")
    return

@app.cell
def _(dt, reloaded):
    assert reloaded.dt == float(dt.value)
    assert reloaded.num_iterations == 1
    return


if __name__ == "__main__":
    app.run()
