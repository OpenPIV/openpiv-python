# OpenPIV marimo notebooks

One interactive notebook per solved issue. Each uses a reactive control, a
real OpenPIV call, a measured outcome with units, and an assertion against an
independent expectation (a known shift / saved value / shape). Outputs go to
temporary directories only.

| Issue | Notebook | Experiment |
|---|---|---|
| #293 | `293_yaml_settings.py` | YAML save / reload round-trip |
| #389 | `389_shared_processor.py` | Shared `PIVProcessor`, 1 vs many passes |
| #390 | `390_backend_parity.py` | auto / scipy / rust selection and parity |
| #391 | `391_array_vs_batch_scaling.py` | Array vs batch scaling |
| #395 | `395_dt_and_outliers.py` | dt scaling + `global_std` |
| #394 | `394_analytical_flows.py` | Known shift: RMSE / P95 / bias |
| #397 | `397_result_labels.py` | Safe vs rejected result labels |
| #398 | `398_mask_roundtrip.py` | Mask sidecar round-trip |
| #399 | `399_signed_shear.py` | Signed shear, Cartesian row alignment |
| #400 | `400_dynamic_exclusion.py` | Bright-object dynamic exclusion |
| #401 | `401_prepare_images_union.py` | Static + pair-local mask union |
| #402 | `402_search_sizes.py` | Implicit vs explicit search sizes |
| #403 | `403_setup_failure.py` | Setup failure isolation |
| #404 | `404_replay_saved_yaml.py` | Mutate, then replay saved YAML |
| #405 | `405_numpy_integer_geometry.py` | NumPy integer geometry after reload |

Install marimo first (it is not a dependency of OpenPIV itself):

```bash
uv run --with marimo marimo edit openpiv/examples/marimo/293_yaml_settings.py
# or: pip install marimo, then `marimo edit openpiv/examples/marimo/293_yaml_settings.py`
```
