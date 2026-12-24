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
    mo.md(f"Save settings with `dt={dt.value}` to a YAML sidecar, reload, and process the same pair with both.")
    return dt

@app.cell
def _(np):
    _rng = np.random.default_rng(42)
    _a = _rng.integers(0, 256, (192, 192), dtype=np.uint8)
    a_img = _a
    b_img = np.roll(_a, (2, 3), axis=(0, 1))
    return a_img, b_img


@app.cell
def _(a_img, b_img, dt, windef):
    import tempfile, pathlib
    _s = windef.Settings(num_iterations=1, dt=float(dt.value))
    _before = windef.PIVProcessor(_s).process(a_img, b_img)
    _path = pathlib.Path(tempfile.mkdtemp()) / "settings.yaml"
    _s.to_yaml(_path)
    reloaded = windef.Settings.from_yaml(_path)
    _after = windef.PIVProcessor(reloaded).process(a_img, b_img)
    return _after, _before, reloaded

@app.cell
def _(mo, np, _after, _before, reloaded):
    mo.md(f"Reloaded `dt={reloaded.dt}`; median (u, v) before **({np.median(_before[2]):.3f}, {np.median(_before[3]):.3f}) px**, after **({np.median(_after[2]):.3f}, {np.median(_after[3]):.3f}) px**.")
    return

@app.cell
def _(dt, np, _after, _before, reloaded):
    assert reloaded.dt == float(dt.value) and reloaded.num_iterations == 1
    assert np.allclose(np.median(_before[2]), np.median(_after[2]), atol=1e-9)
    assert np.allclose(np.median(_before[3]), np.median(_after[3]), atol=1e-9)
    return

if __name__ == "__main__":
    app.run()
