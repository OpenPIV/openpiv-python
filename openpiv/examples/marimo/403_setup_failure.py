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
    mo.md(f"Injected failure: `{fail_mode.value}`. A failure during `windef.piv` must surface the first exception and leave no reserved results directory behind.")
    return fail_mode

@app.cell
def _(fail_mode, windef):
    import pathlib, tempfile
    from openpiv import settings as _settings_io
    _tmp = pathlib.Path(tempfile.mkdtemp())
    _s = windef.Settings(save_path=_tmp, num_iterations=1)
    if fail_mode.value == "none":
        outcome = "no failure injected (batch would run on bundled test1 data)"
        reserved = None
    else:
        _orig = _settings_io._write_yaml
        def _boom(path, data):
            if fail_mode.value == "metadata" or "settings" in str(path):
                raise RuntimeError(f"injected {fail_mode.value} failure")
            return _orig(path, data)
        _settings_io._write_yaml = _boom
        try:
            windef.piv(_s)
            outcome = "unexpected success"
        except Exception as _e:
            outcome = f"raised: {type(_e).__name__}: {_e}"
        finally:
            _settings_io._write_yaml = _orig
        reserved = list(_tmp.glob("OpenPIV_results_*"))
    return outcome, reserved

@app.cell
def _(mo, outcome, reserved):
    mo.md(f"**{outcome}**\nReserved directories left: `{reserved}`")
    return

@app.cell
def _(fail_mode, outcome, reserved):
    if fail_mode.value == "metadata":
        assert reserved == [], f"metadata failure must remove the reservation: {reserved}"
    elif fail_mode.value == "snapshot":
        assert len(reserved) == 1 and (reserved[0] / "run_metadata.yaml").exists(), "snapshot failure must preserve the non-empty results directory"
    assert outcome
    return

if __name__ == "__main__":
    app.run()
