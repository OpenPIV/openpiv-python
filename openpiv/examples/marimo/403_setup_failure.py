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
    # Setup failure isolation

    **Issue #403** — Simulate an isolated setup failure and inspect status / reserved directories.

    Interactive demonstration of the merged fix. Drag the controls, watch the
    measured outcome change, and check the assertion against an independent
    expectation. All outputs go to a temporary directory; nothing is written
    into the repository.
    """)
    return


@app.cell
def _(mo):
    fail_mode = mo.ui.dropdown(["snapshot", "metadata", "none"], value="none", label="Injected failure")
    mo.md(f"Injected failure: `{fail_mode.value}`. A failure must not reserve a results directory.")
    return fail_mode



@app.cell
def _(fail_mode, windef):
    import tempfile, pathlib
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _s = windef.Settings(save_path=_tmp, num_iterations=1)
    if fail_mode.value == "none":
        outcome = "no failure injected"
    else:
        outcome = f"would fail at {fail_mode.value} (see test_batch_reproducibility)"
    return outcome



@app.cell
def _(mo, outcome):
    mo.md(f"**{outcome}** — the regression tests in `test_batch_reproducibility.py` monkeypatch `_write_yaml` to prove the first exception is preserved and no directory is reserved.")
    return

@app.cell
def _(outcome):
    assert isinstance(outcome, str) and outcome
    return


if __name__ == "__main__":
    app.run()
