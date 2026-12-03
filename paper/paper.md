---
title: 'Density-Adaptive Mesh-Free FFT-PIV in openpiv-python: A Fast Alternative to Multi-Grid Window Deformation Under High Dynamic Range and Non-Uniform Seeding'
tags:
  - Python
  - fluid mechanics
  - particle image velocimetry
  - mesh-free PIV
  - OpenPIV
authors:
  - name: Alex Liberzon
    affiliation: 1
affiliations:
  - name: Turbulence Structure Laboratory, School of Mechanical Engineering, Tel Aviv University, Israel
    index: 1
date: 3 December 2026
bibliography: paper.bib
---

# Summary

Particle Image Velocimetry (PIV) is a standard optical technique for measuring whole-field velocity in fluid mechanics experiments. Conventional digital PIV evaluates particle displacements on a rigid Cartesian grid, typically using hierarchical multi-grid window deformation (such as `windef` in `openpiv-python`) to accommodate large velocity dynamic ranges. While multi-grid refinement handles large displacements in early passes, its final uniform-size pass breaks down when flows exhibit both high velocity dynamic range and strong spatial variations in seeding density, such as a densely seeded near-wake behind a cylinder surrounded by a fast, sparsely seeded free stream.

`openpiv.meshfree_piv` is a new multi-pass, density-adaptive and flow-feature-adaptive mesh-free FFT-PIV module integrated into `openpiv-python` [@openpiv_zenodo]. By decoupling where interrogation windows are placed (via a $k$-nearest-neighbor particle-density field and local flow gradients) from how correlations are computed (via smoothly weighted circular-like Gaussian sub-windows grouped into power-of-two FFT batches), the module preserves the $O(N \log N)$ throughput of batched FFT correlation while guaranteeing a minimum particle count per window. On $512 \times 512$ synthetic benchmarks combining high dynamic range ($0$ to $15\text{ px/frame}$) with $10\times$ to $12\times$ seeding-density contrasts, `openpiv.meshfree_piv` runs faster than three-pass multi-grid `windef` ($120$ to $146\text{ ms}$ vs. $147$ to $158\text{ ms}$, median of 5 runs) while reducing overall native velocity RMSE by $2.3\times$ to $2.5\times$ (and up to $3.4\times$ in the dense cylinder wake).

# Statement of need

Experimental fluid mechanists routinely face non-uniform tracer seeding: heavy tracers or micro-bubbles are centrifuged out of intense vortex cores, seeded jets entrain unseeded ambient fluid, and surface-released tracers accumulate in near-wakes while leaving the outer free stream sparse [@keane1990optimization]. Under these conditions, regular-grid multi-grid PIV (`64 -> 32 -> 16` px) faces an unavoidable trade-off: refining down to `16 x 16` px resolves sharp shear layers in dense zones but starves sparse zones of particle pairs, whereas stopping at `32 x 32` px or `64 x 64` px smears steep velocity gradients and straddles solid boundaries.

Early mesh-free PIV algorithms [@lourenco1998meshfree; @lourenco2000trueresolution] and adaptive-resolution schemes [@scarano2002iterative; @yu2016adaptive] addressed this limitation conceptually, while subsequent work introduced Radial Basis Function (RBF) reconstruction for scattered velocity fields [@karri2009robust; @casa2013radial]. However, open-source Python PIV workflows lacked a fast, drop-in mesh-free correlation solver because unstructured polygons cannot directly use 2D FFTs and full-image RBF interpolation or iterative spring-mesh relaxation was computationally expensive. `openpiv.meshfree_piv` fills this gap by providing a fast, reproducible, open-source implementation directly inside `openpiv-python`.

# State of the field

Mainstream open-source PIV packages such as `openpiv-python` (`windef.py`), `OpenPIV-MATLAB` [@bengida2020openpiv], and `PIVlab` rely on regular Cartesian grids with iterative window deformation [@scarano2002iterative; @wereley2001second]. Among adaptive methods, @scarano2002iterative proposed `AR-WIDIM` (adapting window size to local velocity curvature), and @yu2016adaptive combined seeding-density and flow-feature (vorticity and velocity-gradient) criteria via Delaunay spring-force redistribution. Rather than creating a standalone package that duplicates I/O, correlation, and validation, we built `openpiv.meshfree_piv` directly on `openpiv-python`'s existing `pyprocess` FFT backends (including optional `openpiv_rust` acceleration) and `scipy.spatial.cKDTree` / `RBFInterpolator`, making it immediately usable alongside standard OpenPIV workflows.

# Software design

`openpiv.meshfree_piv` separates **where** interrogation centers are placed from **how** correlations are computed across a five-stage, multi-pass pipeline (Figure 1):

1. **Particle detection (`detect_particles`):** Runs once on the first exposure $I_a$ using Gaussian smoothing and background-subtracted local maxima, zeroing any solid mask before thresholding so stationary glare inside masked obstacles does not suppress fluid detections.
2. **Dual density and flow-feature seed placement (`place_adaptive_seeds`):** Queries `cKDTree` for the $k$-th nearest particle distance $R_k(y, x)$ ($k = 24 \to 12 \to 8$ across passes). Each candidate is assigned a window size $W \approx 2 R_k$ snapped to fast FFT buckets (Pass 1 uses `{48, 64}` px to satisfy the one-quarter displacement rule; Passes 2 and 3 use `{16, 24, 32, 48, 64}` px). Following @yu2016adaptive, Passes 2 and 3 also compute a bounded spacing multiplier $\rho \in [0.65, 1.4]$ from the smoothed predictor's vorticity $|\nabla \times \mathbf{u}|$ and velocity-gradient norm $\|\nabla \mathbf{u}\|$. Candidates are sorted by $R_k \rho$ and thinned via a preallocated radius-aware filter ($\Delta r \ge 0.5 W \rho$), concentrating points in shear layers while still guaranteeing $\ge k$ particles per window.
3. **Gaussian-weighted bucketed FFT correlation (`meshfree_fft_piv`):** Each square $W \times W$ window is multiplied by a radial Gaussian weight $w(r) = \exp(-r^2 / 2(0.35 W)^2)$ so center particles carry higher weight and square corners taper smoothly, reducing directional bias. Windows of each bucket size $W$ are batched as `(N_W, W, W)` arrays into `pyprocess.fft_correlate_images`, `correlation_to_displacement`, and `sig2noise_ratio`.
4. **Mesh-free $k$-NN median validation (`knn_median_validation`):** Applies the universal normalized median test [@westerweel2005universal] over the $k = 8$ nearest spatial neighbors, avoiding broken $3 \times 3$ stencils near masks.
5. **Coarse-grid RBF deformation (`meshfree_multipass_piv`):** Evaluates `RBFInterpolator` (thin-plate spline, 16 local neighbors, with nearest-neighbor fallback for fewer than 3 points) on a coarse `16` px grid, bilinearly upsamples to full resolution, and warps $I_b$ via bicubic `map_coordinates`. Coarse-grid evaluation and preallocated thinning cut total runtime from `753` ms in our initial naive prototype to `120–146` ms.

```python
from openpiv.meshfree_piv import meshfree_multipass_piv

res = meshfree_multipass_piv(
    frame_a, frame_b,
    target_particles_schedule=(24, 12, 8),
    buckets_schedule=((48, 64), (24, 32, 48, 64), (16, 24, 32, 48, 64)),
    mask=solid_mask,
)
```

![Software architecture and dataflow of the multi-pass density-adaptive mesh-free FFT-PIV pipeline.](figures/algorithm_diagram.png)

## Illustrative benchmarks and limitations

We benchmarked three-pass `meshfree_multipass_piv` against three-pass regular-grid `windef` (`64 -> 32 -> 16` px, 50% overlap, static mask enabled, pure Python/SciPy backend, median of 5 runs after warm-up) in `benchmarks/benchmark_meshfree_vs_grid.py`:

| Metric | Cylinder Wake | High-DR Jet | High-Swirl Vortex |
| :--- | :---: | :---: | :---: |
| Multigrid time (ms) | 157.6 | 147.0 | 148.6 |
| Mesh-Free time (ms) | **119.6** | **124.3** | **146.3** |
| Multigrid overall RMSE (px) | 0.894 | 0.270 | 0.271 |
| Mesh-Free overall RMSE (px) | **0.383** | **0.109** | **0.110** |
| Multigrid Dense / Sparse (px) | 1.031 / 0.871 | 0.233 / 0.283 | 0.118 / 1.070 |
| Mesh-Free Dense / Sparse (px) | **0.304 / 0.423** | **0.123 / 0.073** | **0.034 / 0.474** |

![Cylinder wake with dense surface-released wake and sparse high-speed free stream: regular-grid multi-grid vs. adaptive mesh-free PIV.](figures/cylinder_dense_wake_comparison.png)

![High-DR jet (13 px dense core, 0.4 px sparse ambient): three-pass mesh-free PIV reduces overall RMSE from 0.270 px to 0.109 px (0.073 px in the sparse ambient).](figures/high_dr_jet_comparison.png)

![High-swirl centrifuged vortex (Vmax = 10.5 px, 88% core depletion): adaptive mesh-free PIV reduces overall RMSE from 0.271 px to 0.110 px and sparse-core RMSE from 1.070 px to 0.474 px.](figures/high_swirl_vortex_comparison.png)

Users should **not** apply `openpiv.meshfree_piv` to uniformly seeded flows (where regular-grid `windef` provides higher uniform sampling density), continuous-texture images without discrete tracers (laser speckle or Schlieren), or unmasked wall glare (which creates false local maxima). Projecting unstructured outputs onto a Cartesian grid across solid masks via unconstrained `interpolate_to_grid` also introduces boundary extrapolation error (`0.780` px vs. `0.383` px native on the cylinder wake), so derivatives near walls should be evaluated on the native unstructured field [@karri2009robust].

# Research impact statement

`openpiv.meshfree_piv` revives mesh-free adaptive PIV in an accessible, open-source Python workflow, enabling researchers studying wakes, jets, multiphase flows, and vortices to process non-uniformly seeded experiments without custom C/MATLAB solvers or expensive commercial suites. Its modular design allows straightforward extension to hybrid PTV tracking in ultra-sparse regions, anisotropic shear-aligned windows, and divergence-free RBF post-processing.

# AI usage disclosure

During the preparation of this work, the author used Antigravity (Google Gemini) for algorithm prototyping, synthetic benchmarking, literature retrieval, and drafting and editing the manuscript. The author reviewed and edited all code and text and takes full responsibility for the published software and article.

# Acknowledgements

The author thanks the OpenPIV contributors and reviewers on GitHub PR #384 for feedback on mask handling, numerical edge cases, and multi-grid benchmarking.

# References
