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
    # Adjacent mask round-trip and symlink rejection

    **Issue #398** — Save a static mask as a sidecar, reload it, and reject symlinked masks.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    extent = mo.ui.slider(16, 128, value=64, step=16, label="Mask block extent (px)")
    mo.md(f"Static mask block of {extent.value}×{extent.value} px at [64:64+extent, 64:64+extent].")
    return extent

@app.cell
def _(extent, np, windef):
    import tempfile, pathlib
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _mask = np.zeros((192, 192), dtype=bool)
    _e = int(extent.value)
    _mask[64:64 + _e, 64:64 + _e] = True
    _s = windef.Settings(static_mask=_mask)
    _path = _tmp / "settings.yaml"
    _s.to_yaml(_path)
    reloaded = windef.Settings.from_yaml(_path)
    return reloaded, _tmp

@app.cell
def _(mo, np, reloaded):
    mo.md(f"Reloaded mask: {int(np.sum(reloaded.static_mask))} masked pixels, shape {reloaded.static_mask.shape}.")
    return

@app.cell
def _(extent, np, reloaded, windef, _tmp):
    assert int(np.sum(reloaded.static_mask)) == int(extent.value) ** 2
    assert reloaded.static_mask.dtype == bool
    _yaml = _tmp / "symlink.yaml"
    _yaml.write_text("static_mask: symlink.mask.npy")
    np.save(_tmp / "target.npy", np.ones((4, 4), dtype=bool))
    (_tmp / "symlink.mask.npy").symlink_to(_tmp / "target.npy")
    try:
        windef.Settings.from_yaml(_yaml)
    except ValueError:
        pass
    else:
        raise AssertionError("symlinked mask was not rejected")
    return

if __name__ == "__main__":
    app.run()
