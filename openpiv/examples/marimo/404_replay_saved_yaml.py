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
    # Mutate settings, replay saved YAML

    **Issue #404** — Mutate the original settings and mask, replay the saved YAML, compare.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    passes = mo.ui.slider(1, 2, value=1, label="Passes")
    mo.md(f"Save settings, mutate the in-memory copy, reload from YAML, and process.")
    return passes



@app.cell
def _(passes, windef):
    import tempfile, pathlib
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _s = windef.Settings(num_iterations=int(passes.value), backend="scipy")
    _path = _tmp / "settings.yaml"
    _s.to_yaml(_path)
    _s.num_iterations = 99  # mutate after saving
    reloaded = windef.Settings.from_yaml(_path)
    return reloaded



@app.cell
def _(mo, passes, reloaded):
    mo.md(f"Reloaded `num_iterations={reloaded.num_iterations}` (saved value), not the mutated `99`.")
    return

@app.cell
def _(passes, reloaded):
    assert reloaded.num_iterations == int(passes.value)
    return


if __name__ == "__main__":
    app.run()
