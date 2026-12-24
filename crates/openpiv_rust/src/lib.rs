use num_complex::Complex;
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, ToPyArray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

type PyF64Array1<'py> = Bound<'py, PyArray1<f64>>;
type PyF64Array2<'py> = Bound<'py, PyArray2<f64>>;

/// Safely extracts or linearizes an ndarray view into a C-contiguous slice [N, H, W].
fn to_c_contiguous<'a>(arr: &'a numpy::ndarray::ArrayView3<'a, f64>) -> Cow<'a, [f64]> {
    if let Some(s) = arr.as_slice() {
        Cow::Borrowed(s)
    } else {
        let n = arr.shape()[0];
        let h = arr.shape()[1];
        let w = arr.shape()[2];
        let mut vec = Vec::with_capacity(n * h * w);
        for i in 0..n {
            for r in 0..h {
                for c in 0..w {
                    vec.push(arr[[i, r, c]]);
                }
            }
        }
        Cow::Owned(vec)
    }
}

/// Safely extracts or linearizes an ndarray 2D view into a C-contiguous slice [H, W].
fn to_c_contiguous_2d<'a, T: Copy>(arr: &'a numpy::ndarray::ArrayView2<'a, T>) -> Cow<'a, [T]> {
    if let Some(s) = arr.as_slice() {
        Cow::Borrowed(s)
    } else {
        let h = arr.shape()[0];
        let w = arr.shape()[1];
        let mut vec = Vec::with_capacity(h * w);
        for r in 0..h {
            for c in 0..w {
                vec.push(arr[[r, c]]);
            }
        }
        Cow::Owned(vec)
    }
}

/// Engine for Circular 2D cross-correlation (OpenPIV standard mode)
struct CircularEngine2D {
    h: usize,
    w: usize,
    w_freq: usize,
    r2c_row: Arc<dyn RealToComplex<f64>>,
    c2r_row: Arc<dyn ComplexToReal<f64>>,
    c2c_col_fwd: Arc<dyn Fft<f64>>,
    c2c_col_inv: Arc<dyn Fft<f64>>,
}

/// Thread-safe global cache of pre-planned FFT engines, keyed by `(h, w)`.
///
/// Constructing `CircularEngine2D`/`FullEngine2D` allocates and plans several
/// FFTs; in multi-pass PIV the same window size recurs every pass and every
/// window, so caching the (immutable) plans avoids repeated planning. Scratch
/// buffers are NOT cached — `create_scratch` yields per-call scratch, and
/// `correlate_pair` takes `&self`, so cached engines are safe to share across
/// Rayon threads.
type CircularCache = Mutex<HashMap<(usize, usize), Arc<CircularEngine2D>>>;
type FullCache = Mutex<HashMap<(usize, usize), Arc<FullEngine2D>>>;

fn circular_engine_cache() -> &'static CircularCache {
    static CACHE: OnceLock<CircularCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn full_engine_cache() -> &'static FullCache {
    static CACHE: OnceLock<FullCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Get a cached (or newly built and cached) circular correlation engine.
fn cached_circular_engine(h: usize, w: usize) -> Arc<CircularEngine2D> {
    let mut cache = circular_engine_cache().lock().unwrap();
    cache
        .entry((h, w))
        .or_insert_with(|| Arc::new(CircularEngine2D::new(h, w)))
        .clone()
}

/// Get a cached (or newly built and cached) full linear correlation engine.
fn cached_full_engine(win_h: usize, win_w: usize) -> Arc<FullEngine2D> {
    let mut cache = full_engine_cache().lock().unwrap();
    cache
        .entry((win_h, win_w))
        .or_insert_with(|| Arc::new(FullEngine2D::new(win_h, win_w)))
        .clone()
}

struct CircularScratch {
    freq_a: Vec<Complex<f64>>,
    freq_b: Vec<Complex<f64>>,
    row_scratch_fwd: Vec<Complex<f64>>,
    col_scratch_fwd: Vec<Complex<f64>>,
    row_scratch_inv: Vec<Complex<f64>>,
    col_scratch_inv: Vec<Complex<f64>>,
    col_buf: Vec<Complex<f64>>,
    in_row_copy: Vec<f64>,
    temp_real: Vec<f64>,
}

impl CircularEngine2D {
    fn new(h: usize, w: usize) -> Self {
        let mut real_planner = RealFftPlanner::<f64>::new();
        let r2c_row = real_planner.plan_fft_forward(w);
        let c2r_row = real_planner.plan_fft_inverse(w);

        let mut c2c_planner = FftPlanner::<f64>::new();
        let c2c_col_fwd = c2c_planner.plan_fft_forward(h);
        let c2c_col_inv = c2c_planner.plan_fft_inverse(h);

        let w_freq = w / 2 + 1;

        Self {
            h,
            w,
            w_freq,
            r2c_row,
            c2r_row,
            c2c_col_fwd,
            c2c_col_inv,
        }
    }

    fn create_scratch(&self) -> CircularScratch {
        CircularScratch {
            freq_a: vec![Complex::new(0.0, 0.0); self.h * self.w_freq],
            freq_b: vec![Complex::new(0.0, 0.0); self.h * self.w_freq],
            row_scratch_fwd: self.r2c_row.make_scratch_vec(),
            col_scratch_fwd: vec![Complex::new(0.0, 0.0); self.c2c_col_fwd.get_inplace_scratch_len()],
            row_scratch_inv: self.c2r_row.make_scratch_vec(),
            col_scratch_inv: vec![Complex::new(0.0, 0.0); self.c2c_col_inv.get_inplace_scratch_len()],
            col_buf: vec![Complex::new(0.0, 0.0); self.h],
            in_row_copy: vec![0.0; self.w],
            temp_real: vec![0.0; self.h * self.w],
        }
    }

    fn correlate_pair(
        &self,
        window_a: &[f64],
        window_b: &[f64],
        out_slice: &mut [f64],
        normalized_correlation: bool,
        scratch: &mut CircularScratch,
    ) {
        let h = self.h;
        let w = self.w;
        let w_freq = self.w_freq;

        // 1. Forward 2D Real FFT for window A
        for r in 0..h {
            scratch.in_row_copy.copy_from_slice(&window_a[r * w..(r + 1) * w]);
            let out_row = &mut scratch.freq_a[r * w_freq..(r + 1) * w_freq];
            let _ = self.r2c_row.process_with_scratch(&mut scratch.in_row_copy, out_row, &mut scratch.row_scratch_fwd);
        }
        for c in 0..w_freq {
            for r in 0..h {
                scratch.col_buf[r] = scratch.freq_a[r * w_freq + c];
            }
            self.c2c_col_fwd
                .process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_fwd);
            for r in 0..h {
                scratch.freq_a[r * w_freq + c] = scratch.col_buf[r];
            }
        }

        // 2. Forward 2D Real FFT for window B
        for r in 0..h {
            scratch.in_row_copy.copy_from_slice(&window_b[r * w..(r + 1) * w]);
            let out_row = &mut scratch.freq_b[r * w_freq..(r + 1) * w_freq];
            let _ = self.r2c_row.process_with_scratch(&mut scratch.in_row_copy, out_row, &mut scratch.row_scratch_fwd);
        }
        for c in 0..w_freq {
            for r in 0..h {
                scratch.col_buf[r] = scratch.freq_b[r * w_freq + c];
            }
            self.c2c_col_fwd
                .process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_fwd);
            for r in 0..h {
                scratch.freq_b[r * w_freq + c] = scratch.col_buf[r];
            }
        }

        // 3. Frequency domain cross-correlation: Fa.conj() * Fb
        for i in 0..(h * w_freq) {
            scratch.freq_a[i] = scratch.freq_a[i].conj() * scratch.freq_b[i];
        }

        // 4. Inverse 2D Real FFT on freq_a
        for c in 0..w_freq {
            for r in 0..h {
                scratch.col_buf[r] = scratch.freq_a[r * w_freq + c];
            }
            self.c2c_col_inv
                .process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_inv);
            for r in 0..h {
                scratch.freq_a[r * w_freq + c] = scratch.col_buf[r];
            }
        }

        for r in 0..h {
            let in_freq_row = &mut scratch.freq_a[r * w_freq..(r + 1) * w_freq];
            // Enforce strictly 0 imaginary residuals at DC and Nyquist frequencies
            in_freq_row[0].im = 0.0;
            if w.is_multiple_of(2) {
                in_freq_row[w_freq - 1].im = 0.0;
            }
            let out_real_row = &mut scratch.temp_real[r * w..(r + 1) * w];
            let _ = self.c2r_row.process_with_scratch(in_freq_row, out_real_row, &mut scratch.row_scratch_inv);
        }

        // 5. Normalization scale factor + 2D fftshift
        // Note: realfft inverse FFT does not normalize by (h*w), whereas scipy.fft.irfft2 does.
        // When normalized_correlation=True, scipy also divides by (h*w) again, requiring (1/(h*w))^2 in Rust.
        let fft_norm = 1.0 / ((h * w) as f64);
        let scale = if normalized_correlation {
            fft_norm * fft_norm
        } else {
            fft_norm
        };

        let shift_r = h / 2;
        let shift_c = w / 2;

        for r in 0..h {
            let target_r = (r + shift_r) % h;
            for c in 0..w {
                let target_c = (c + shift_c) % w;
                out_slice[target_r * w + target_c] = scratch.temp_real[r * w + c] * scale;
            }
        }
    }
}

struct LinearScratch {
    freq_a: Vec<Complex<f64>>,
    freq_b: Vec<Complex<f64>>,
    row_scratch_fwd: Vec<Complex<f64>>,
    col_scratch_fwd: Vec<Complex<f64>>,
    row_scratch_inv: Vec<Complex<f64>>,
    col_scratch_inv: Vec<Complex<f64>>,
    col_buf: Vec<Complex<f64>>,
    in_row_pad: Vec<f64>,
    temp_real: Vec<f64>,
}

/// Engine for Full Linear 2D cross-correlation (matches scipy.signal.correlate mode='full')
struct FullEngine2D {
    win_h: usize,
    win_w: usize,
    out_h: usize,
    out_w: usize,
    fft_h: usize,
    fft_w: usize,
    w_freq: usize,
    r2c_row: Arc<dyn RealToComplex<f64>>,
    c2r_row: Arc<dyn ComplexToReal<f64>>,
    c2c_col_fwd: Arc<dyn Fft<f64>>,
    c2c_col_inv: Arc<dyn Fft<f64>>,
}

impl FullEngine2D {
    fn new(win_h: usize, win_w: usize) -> Self {
        let out_h = 2 * win_h - 1;
        let out_w = 2 * win_w - 1;

        let fft_h = out_h.next_power_of_two();
        let fft_w = out_w.next_power_of_two();

        let mut real_planner = RealFftPlanner::<f64>::new();
        let r2c_row = real_planner.plan_fft_forward(fft_w);
        let c2r_row = real_planner.plan_fft_inverse(fft_w);

        let mut c2c_planner = FftPlanner::<f64>::new();
        let c2c_col_fwd = c2c_planner.plan_fft_forward(fft_h);
        let c2c_col_inv = c2c_planner.plan_fft_inverse(fft_h);

        let w_freq = fft_w / 2 + 1;

        Self {
            win_h,
            win_w,
            out_h,
            out_w,
            fft_h,
            fft_w,
            w_freq,
            r2c_row,
            c2r_row,
            c2c_col_fwd,
            c2c_col_inv,
        }
    }

    fn create_scratch(&self) -> LinearScratch {
        LinearScratch {
            freq_a: vec![Complex::new(0.0, 0.0); self.fft_h * self.w_freq],
            freq_b: vec![Complex::new(0.0, 0.0); self.fft_h * self.w_freq],
            row_scratch_fwd: self.r2c_row.make_scratch_vec(),
            col_scratch_fwd: vec![Complex::new(0.0, 0.0); self.c2c_col_fwd.get_inplace_scratch_len()],
            row_scratch_inv: self.c2r_row.make_scratch_vec(),
            col_scratch_inv: vec![Complex::new(0.0, 0.0); self.c2c_col_inv.get_inplace_scratch_len()],
            col_buf: vec![Complex::new(0.0, 0.0); self.fft_h],
            in_row_pad: vec![0.0; self.fft_w],
            temp_real: vec![0.0; self.fft_h * self.fft_w],
        }
    }

    fn correlate_pair(&self, window_a: &[f64], window_b: &[f64], out_slice: &mut [f64], scratch: &mut LinearScratch) {
        let win_h = self.win_h;
        let win_w = self.win_w;
        let out_h = self.out_h;
        let out_w = self.out_w;
        let fft_h = self.fft_h;
        let fft_w = self.fft_w;
        let w_freq = self.w_freq;

        // 1. Forward 2D Real FFT for padded window A
        for r in 0..fft_h {
            scratch.in_row_pad.fill(0.0);
            if r < win_h {
                scratch.in_row_pad[..win_w].copy_from_slice(&window_a[r * win_w..(r + 1) * win_w]);
            }
            let out_row = &mut scratch.freq_a[r * w_freq..(r + 1) * w_freq];
            let _ = self.r2c_row.process_with_scratch(&mut scratch.in_row_pad, out_row, &mut scratch.row_scratch_fwd);
        }
        for c in 0..w_freq {
            for r in 0..fft_h {
                scratch.col_buf[r] = scratch.freq_a[r * w_freq + c];
            }
            self.c2c_col_fwd
                .process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_fwd);
            for r in 0..fft_h {
                scratch.freq_a[r * w_freq + c] = scratch.col_buf[r];
            }
        }

        // 2. Forward 2D Real FFT for padded window B
        for r in 0..fft_h {
            scratch.in_row_pad.fill(0.0);
            if r < win_h {
                scratch.in_row_pad[..win_w].copy_from_slice(&window_b[r * win_w..(r + 1) * win_w]);
            }
            let out_row = &mut scratch.freq_b[r * w_freq..(r + 1) * w_freq];
            let _ = self.r2c_row.process_with_scratch(&mut scratch.in_row_pad, out_row, &mut scratch.row_scratch_fwd);
        }
        for c in 0..w_freq {
            for r in 0..fft_h {
                scratch.col_buf[r] = scratch.freq_b[r * w_freq + c];
            }
            self.c2c_col_fwd
                .process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_fwd);
            for r in 0..fft_h {
                scratch.freq_b[r * w_freq + c] = scratch.col_buf[r];
            }
        }

        // 3. Frequency domain cross-correlation: Fa * Fb.conj()
        // Matches scipy.signal.correlate(a, b, mode='full')
        for i in 0..(fft_h * w_freq) {
            scratch.freq_a[i] = scratch.freq_a[i] * scratch.freq_b[i].conj();
        }

        // 4. Inverse 2D Real FFT
        for c in 0..w_freq {
            for r in 0..fft_h {
                scratch.col_buf[r] = scratch.freq_a[r * w_freq + c];
            }
            self.c2c_col_inv
                .process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_inv);
            for r in 0..fft_h {
                scratch.freq_a[r * w_freq + c] = scratch.col_buf[r];
            }
        }

        for r in 0..fft_h {
            let in_freq_row = &mut scratch.freq_a[r * w_freq..(r + 1) * w_freq];
            in_freq_row[0].im = 0.0;
            if fft_w.is_multiple_of(2) {
                in_freq_row[w_freq - 1].im = 0.0;
            }
            let out_real_row = &mut scratch.temp_real[r * fft_w..(r + 1) * fft_w];
            let _ = self.c2r_row.process_with_scratch(in_freq_row, out_real_row, &mut scratch.row_scratch_inv);
        }

        let scale = 1.0 / ((fft_h * fft_w) as f64);

        // 5. Crop and unshift into out_slice
        for r in 0..out_h {
            let r_idx = (r as isize - (win_h as isize - 1)).rem_euclid(fft_h as isize) as usize;
            for c in 0..out_w {
                let c_idx = (c as isize - (win_w as isize - 1)).rem_euclid(fft_w as isize) as usize;
                out_slice[r * out_w + c] = scratch.temp_real[r_idx * fft_w + c_idx] * scale;
            }
        }
    }
}

/// Circular batched cross-correlation (OpenPIV standard mode, returns (N, H, W))
/// Core circular FFT correlation: (n,h,w) + (n,h,w) -> (n,h,w).
/// No Python/GIL handling; caller wraps in py.detach if needed.
fn fft_correlate_circular_core(
    a: &numpy::ndarray::ArrayView3<f64>,
    b: &numpy::ndarray::ArrayView3<f64>,
    normalized_correlation: bool,
) -> PyResult<numpy::ndarray::Array3<f64>> {
    if a.shape() != b.shape() {
        return Err(PyValueError::new_err(format!(
            "Shape mismatch: windows_a has shape {:?}, but windows_b has shape {:?}",
            a.shape(),
            b.shape()
        )));
    }
    if a.shape()[0] == 0 || a.shape()[1] == 0 || a.shape()[2] == 0 {
        return Err(PyValueError::new_err(
            "Window arrays must have non-zero dimensions [N > 0, H > 0, W > 0]"
        ));
    }

    let num_wins = a.shape()[0];
    let win_h = a.shape()[1];
    let win_w = a.shape()[2];
    let win_size = win_h * win_w;

    let engine = cached_circular_engine(win_h, win_w);

    let a_cow = to_c_contiguous(a);
    let b_cow = to_c_contiguous(b);

    let mut final_results = vec![0.0; num_wins * win_size];

    final_results
        .par_chunks_exact_mut(win_size)
        .enumerate()
        .for_each_init(
            || engine.create_scratch(),
            |scratch, (i, out_slice)| {
                let w_a = &a_cow[i * win_size..(i + 1) * win_size];
                let w_b = &b_cow[i * win_size..(i + 1) * win_size];
                engine.correlate_pair(w_a, w_b, out_slice, normalized_correlation, scratch);
            },
        );

    numpy::ndarray::Array3::from_shape_vec([num_wins, win_h, win_w], final_results)
        .map_err(|e| PyValueError::new_err(format!("Reshape error: {e}")))
}

/// PyO3 wrapper for `fft_correlate_circular_core`.
#[pyfunction]
#[pyo3(signature = (windows_a, windows_b, normalized_correlation=true))]
fn fft_correlate_circular<'py>(
    py: Python<'py>,
    windows_a: PyReadonlyArray3<f64>,
    windows_b: PyReadonlyArray3<f64>,
    normalized_correlation: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let a = windows_a.as_array();
    let b = windows_b.as_array();
    let result = py.detach(|| fft_correlate_circular_core(&a, &b, normalized_correlation))?;
    Ok(result.to_pyarray(py))
}

/// Core linear FFT correlation: (n,h,w)+(n,h,w) -> (n,2h-1,2w-1).
/// No Python/GIL handling; caller wraps in py.detach if needed.
fn fast_batch_cross_correlation_core(
    a: &numpy::ndarray::ArrayView3<f64>,
    b: &numpy::ndarray::ArrayView3<f64>,
) -> PyResult<numpy::ndarray::Array3<f64>> {
    if a.shape() != b.shape() {
        return Err(PyValueError::new_err(format!(
            "Shape mismatch: windows_a has shape {:?}, but windows_b has shape {:?}",
            a.shape(),
            b.shape()
        )));
    }
    if a.shape()[0] == 0 || a.shape()[1] == 0 || a.shape()[2] == 0 {
        return Err(PyValueError::new_err(
            "Window arrays must have non-zero dimensions [N > 0, H > 0, W > 0]"
        ));
    }

    let num_wins = a.shape()[0];
    let win_h = a.shape()[1];
    let win_w = a.shape()[2];

    let out_h = 2 * win_h - 1;
    let out_w = 2 * win_w - 1;
    let out_win_size = out_h * out_w;
    let in_win_size = win_h * win_w;

    let engine = cached_full_engine(win_h, win_w);

    let a_cow = to_c_contiguous(a);
    let b_cow = to_c_contiguous(b);

    let mut final_results = vec![0.0; num_wins * out_win_size];

    final_results
        .par_chunks_exact_mut(out_win_size)
        .enumerate()
        .for_each_init(
            || engine.create_scratch(),
            |scratch, (i, out_slice)| {
                let w_a = &a_cow[i * in_win_size..(i + 1) * in_win_size];
                let w_b = &b_cow[i * in_win_size..(i + 1) * in_win_size];
                engine.correlate_pair(w_a, w_b, out_slice, scratch);
            },
        );

    numpy::ndarray::Array3::from_shape_vec([num_wins, out_h, out_w], final_results)
        .map_err(|e| PyValueError::new_err(format!("Reshape error: {e}")))
}

/// PyO3 wrapper for `fast_batch_cross_correlation_core`.
#[pyfunction]
#[pyo3(signature = (windows_a, windows_b))]
fn fast_batch_cross_correlation<'py>(
    py: Python<'py>,
    windows_a: PyReadonlyArray3<f64>,
    windows_b: PyReadonlyArray3<f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let a = windows_a.as_array();
    let b = windows_b.as_array();
    let result = py.detach(|| fast_batch_cross_correlation_core(&a, &b))?;
    Ok(result.to_pyarray(py))
}

/// Linear batched cross-correlation alias (same as fast_batch_cross_correlation)
#[pyfunction]
#[pyo3(signature = (windows_a, windows_b))]
fn fft_correlate_linear<'py>(
    py: Python<'py>,
    windows_a: PyReadonlyArray3<f64>,
    windows_b: PyReadonlyArray3<f64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    fast_batch_cross_correlation(py, windows_a, windows_b)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SubpixelMethod {
    Gaussian,
    Centroid,
    Parabolic,
}

impl SubpixelMethod {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "gaussian" => Ok(SubpixelMethod::Gaussian),
            "centroid" => Ok(SubpixelMethod::Centroid),
            "parabolic" => Ok(SubpixelMethod::Parabolic),
            other => Err(format!("Method not implemented {other}")),
        }
    }
}

pub fn subpixel_peak_position_2d(
    corr: &[f64],
    h: usize,
    w: usize,
    method: SubpixelMethod,
) -> (f64, f64) {
    if h < 3 || w < 3 {
        return (f64::NAN, f64::NAN);
    }

    // 1. Find argmax (peak1_i, peak1_j)
    let mut best_idx = 0;
    let mut best_val = corr[0];
    for (idx, &val) in corr.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }

    let peak1_i = best_idx / w;
    let peak1_j = best_idx % w;

    // 2. Check border condition
    if peak1_i == 0 || peak1_i == h - 1 || peak1_j == 0 || peak1_j == w - 1 {
        return (f64::NAN, f64::NAN);
    }

    // 3. Extract 5-point cross with eps = 1e-7
    const EPS: f64 = 1e-7;
    let c = corr[peak1_i * w + peak1_j] + EPS;
    let cl = corr[(peak1_i - 1) * w + peak1_j] + EPS;
    let cr = corr[(peak1_i + 1) * w + peak1_j] + EPS;
    let cd = corr[peak1_i * w + (peak1_j - 1)] + EPS;
    let cu = corr[peak1_i * w + (peak1_j + 1)] + EPS;

    // 4. Fallback if any point < 0
    let effective_method = if method == SubpixelMethod::Gaussian
        && (c < 0.0 || cl < 0.0 || cr < 0.0 || cd < 0.0 || cu < 0.0)
    {
        SubpixelMethod::Parabolic
    } else {
        method
    };

    match effective_method {
        SubpixelMethod::Centroid => {
            let sum_row = cl + c + cr;
            let sum_col = cd + c + cu;
            let pi = peak1_i as f64;
            let pj = peak1_j as f64;
            let sub_i = if sum_row != 0.0 {
                ((pi - 1.0) * cl + pi * c + (pi + 1.0) * cr) / sum_row
            } else {
                f64::NAN
            };
            let sub_j = if sum_col != 0.0 {
                ((pj - 1.0) * cd + pj * c + (pj + 1.0) * cu) / sum_col
            } else {
                f64::NAN
            };
            (sub_i, sub_j)
        }
        SubpixelMethod::Gaussian => {
            let nom1 = cl.ln() - cr.ln();
            let den1 = 2.0 * cl.ln() - 4.0 * c.ln() + 2.0 * cr.ln();
            let nom2 = cd.ln() - cu.ln();
            let den2 = 2.0 * cd.ln() - 4.0 * c.ln() + 2.0 * cu.ln();

            let offset_i = if den1 != 0.0 { nom1 / den1 } else { 0.0 };
            let offset_j = if den2 != 0.0 { nom2 / den2 } else { 0.0 };

            (peak1_i as f64 + offset_i, peak1_j as f64 + offset_j)
        }
        SubpixelMethod::Parabolic => {
            let den1 = 2.0 * cl - 4.0 * c + 2.0 * cr;
            let den2 = 2.0 * cd - 4.0 * c + 2.0 * cu;

            let offset_i = if den1 != 0.0 { (cl - cr) / den1 } else { 0.0 };
            let offset_j = if den2 != 0.0 { (cd - cu) / den2 } else { 0.0 };

            (peak1_i as f64 + offset_i, peak1_j as f64 + offset_j)
        }
    }
}

/// Find subpixel approximation of the correlation peak for a single 2D correlation map.
#[pyfunction]
#[pyo3(signature = (corr, subpixel_method=None))]
fn find_subpixel_peak_position(
    corr: PyReadonlyArray2<f64>,
    subpixel_method: Option<&str>,
) -> PyResult<(f64, f64)> {
    let method_str = subpixel_method.unwrap_or("gaussian");
    let method = SubpixelMethod::parse(method_str)
        .map_err(PyValueError::new_err)?;

    let arr = corr.as_array();
    let h = arr.shape()[0];
    let w = arr.shape()[1];

    let corr_cow = to_c_contiguous_2d(&arr);
    Ok(subpixel_peak_position_2d(&corr_cow, h, w, method))
}

/// Batched subpixel peak positions for a 3D array of correlation maps (N, H, W).
/// Returns (peaks_i, peaks_j) as 1D arrays of length N.
#[pyfunction]
#[pyo3(signature = (corr, subpixel_method=None))]
fn batch_find_subpixel_peak_position<'py>(
    py: Python<'py>,
    corr: PyReadonlyArray3<f64>,
    subpixel_method: Option<&str>,
) -> PyResult<(PyF64Array1<'py>, PyF64Array1<'py>)> {
    let method_str = subpixel_method.unwrap_or("gaussian");
    let method = SubpixelMethod::parse(method_str)
        .map_err(PyValueError::new_err)?;

    let arr = corr.as_array();
    let num_wins = arr.shape()[0];
    let h = arr.shape()[1];
    let w = arr.shape()[2];
    let win_size = h * w;

    let corr_cow = to_c_contiguous(&arr);

    let mut peaks_i = vec![0.0; num_wins];
    let mut peaks_j = vec![0.0; num_wins];

    py.detach(|| {
        peaks_i
            .par_iter_mut()
            .zip(peaks_j.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (pi, pj))| {
                let win_slice = &corr_cow[idx * win_size..(idx + 1) * win_size];
                let (r, c) = subpixel_peak_position_2d(win_slice, h, w, method);
                *pi = r;
                *pj = c;
            });
    });

    Ok((peaks_i.to_pyarray(py), peaks_j.to_pyarray(py)))
}

/// Batched conversion from correlation maps (N, H, W) to (u, v) displacement grids of shape (n_rows, n_cols).
#[pyfunction]
#[pyo3(signature = (corr, n_rows, n_cols, subpixel_method=None))]
fn batch_correlation_to_displacement<'py>(
    py: Python<'py>,
    corr: PyReadonlyArray3<f64>,
    n_rows: usize,
    n_cols: usize,
    subpixel_method: Option<&str>,
) -> PyResult<(PyF64Array2<'py>, PyF64Array2<'py>)> {
    let method_str = subpixel_method.unwrap_or("gaussian");
    let method = SubpixelMethod::parse(method_str)
        .map_err(PyValueError::new_err)?;

    let arr = corr.as_array();
    let num_wins = arr.shape()[0];
    let h = arr.shape()[1];
    let w = arr.shape()[2];

    if num_wins != n_rows * n_cols {
        return Err(PyValueError::new_err(format!(
            "Number of correlation windows ({num_wins}) does not match n_rows * n_cols ({n_rows} * {n_cols} = {})",
            n_rows * n_cols
        )));
    }

    let win_size = h * w;
    let corr_cow = to_c_contiguous(&arr);

    let default_peak_i = (h / 2) as f64;
    let default_peak_j = (w / 2) as f64;

    let mut u_vec = vec![0.0; num_wins];
    let mut v_vec = vec![0.0; num_wins];

    py.detach(|| {
        u_vec
            .par_iter_mut()
            .zip(v_vec.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (u_val, v_val))| {
                let win_slice = &corr_cow[idx * win_size..(idx + 1) * win_size];
                let (peak_i, peak_j) = subpixel_peak_position_2d(win_slice, h, w, method);
                *u_val = peak_j - default_peak_j;
                *v_val = peak_i - default_peak_i;
            });
    });

    let u_arr = u_vec.to_pyarray(py).reshape([n_rows, n_cols])?;
    let v_arr = v_vec.to_pyarray(py).reshape([n_rows, n_cols])?;

    Ok((u_arr, v_arr))
}

#[inline]
fn compute_nanmedian(slice: &mut [f64]) -> f64 {
    let mut valid_count = 0;
    for i in 0..slice.len() {
        if !slice[i].is_nan() {
            slice.swap(valid_count, i);
            valid_count += 1;
        }
    }
    if valid_count == 0 {
        return f64::NAN;
    }
    let valid = &mut slice[..valid_count];
    valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if valid_count % 2 == 1 {
        valid[valid_count / 2]
    } else {
        (valid[valid_count / 2 - 1] + valid[valid_count / 2]) * 0.5
    }
}

/// Ultra-fast normalized median filter for PIV outlier detection (Westerweel & Scarano 2005)
#[pyfunction]
#[pyo3(signature = (u, v, eps, threshold, size=1))]
fn local_norm_median_val<'py>(
    py: Python<'py>,
    u: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    eps: f64,
    threshold: f64,
    size: usize,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let u_view = u.as_array();
    let v_view = v.as_array();

    if u_view.shape() != v_view.shape() {
        return Err(PyValueError::new_err(format!(
            "u shape {:?} does not match v shape {:?}",
            u_view.shape(),
            v_view.shape()
        )));
    }

    let h = u_view.shape()[0];
    let w = u_view.shape()[1];
    let u_cow = to_c_contiguous_2d(&u_view);
    let v_cow = to_c_contiguous_2d(&v_view);

    let k = 2 * size + 1;
    let total_elements = k * k;

    let mut out_mask = vec![false; h * w];

    py.detach(|| {
        out_mask
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(r, row_mask)| {
                let mut all_u = Vec::with_capacity(total_elements);
                let mut all_v = Vec::with_capacity(total_elements);
                let mut neigh_u = Vec::with_capacity(total_elements - 1);
                let mut neigh_v = Vec::with_capacity(total_elements - 1);
                let mut dev_u = Vec::with_capacity(total_elements - 1);
                let mut dev_v = Vec::with_capacity(total_elements - 1);

                for c in 0..w {
                    let val_u = u_cow[r * w + c];
                    let val_v = v_cow[r * w + c];

                    if val_u.is_nan() || val_v.is_nan() {
                        row_mask[c] = false;
                        continue;
                    }

                    all_u.clear();
                    all_v.clear();
                    neigh_u.clear();
                    neigh_v.clear();

                    for dr in -(size as isize)..=(size as isize) {
                        let nr = r as isize + dr;
                        for dc in -(size as isize)..=(size as isize) {
                            let nc = c as isize + dc;
                            let is_center = dr == 0 && dc == 0;

                            let (u_val, v_val) = if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                                let idx = nr as usize * w + nc as usize;
                                (u_cow[idx], v_cow[idx])
                            } else {
                                (f64::NAN, f64::NAN)
                            };

                            all_u.push(u_val);
                            all_v.push(v_val);
                            if !is_center {
                                neigh_u.push(u_val);
                                neigh_v.push(v_val);
                            }
                        }
                    }

                    let um = compute_nanmedian(&mut all_u);
                    let vm = compute_nanmedian(&mut all_v);

                    let ym_u = compute_nanmedian(&mut neigh_u.clone());
                    let ym_v = compute_nanmedian(&mut neigh_v.clone());

                    if ym_u.is_nan() || ym_v.is_nan() {
                        row_mask[c] = false;
                        continue;
                    }

                    dev_u.clear();
                    for &x in &neigh_u {
                        if !x.is_nan() {
                            dev_u.push((x - ym_u).abs());
                        }
                    }

                    dev_v.clear();
                    for &x in &neigh_v {
                        if !x.is_nan() {
                            dev_v.push((x - ym_v).abs());
                        }
                    }

                    let rm_u = compute_nanmedian(&mut dev_u);
                    let rm_v = compute_nanmedian(&mut dev_v);

                    if rm_u.is_nan() || rm_v.is_nan() {
                        row_mask[c] = false;
                        continue;
                    }

                    let r0ast_u = (val_u - um).abs() / (rm_u + eps);
                    let r0ast_v = (val_v - vm).abs() / (rm_v + eps);

                    if r0ast_u.hypot(r0ast_v) > threshold {
                        row_mask[c] = true;
                    }
                }
            });
    });

    let py_arr = out_mask.to_pyarray(py).reshape([h, w])?;
    Ok(py_arr)
}

/// Batch signal-to-noise ratio calculation across correlation maps in parallel
#[pyfunction]
#[pyo3(signature = (correlation, sig2noise_method="peak2peak", width=2))]
fn sig2noise_ratio<'py>(
    py: Python<'py>,
    correlation: PyReadonlyArray3<'py, f64>,
    sig2noise_method: &str,
    width: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let corr_view = correlation.as_array();
    let num_wins = corr_view.shape()[0];
    let h = corr_view.shape()[1];
    let w = corr_view.shape()[2];
    let win_size = h * w;

    if sig2noise_method != "peak2peak" && sig2noise_method != "peak2mean" {
        return Err(PyValueError::new_err(format!(
            "Invalid sig2noise_method '{sig2noise_method}'. Expected 'peak2peak' or 'peak2mean'"
        )));
    }

    let corr_cow = to_c_contiguous(&corr_view);
    let mut s2n_vec = vec![0.0f64; num_wins];

    py.detach(|| {
        s2n_vec
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, s2n_val)| {
                let win_slice = &corr_cow[idx * win_size..(idx + 1) * win_size];

                // First peak
                let mut max1_val = f64::NEG_INFINITY;
                let mut max1_r = 0;
                let mut max1_c = 0;
                for r in 0..h {
                    for c in 0..w {
                        let v = win_slice[r * w + c];
                        if v > max1_val {
                            max1_val = v;
                            max1_r = r;
                            max1_c = c;
                        }
                    }
                }

                if sig2noise_method == "peak2peak" {
                    if max1_val < 1e-3
                        || max1_r == 0
                        || max1_r == h - 1
                        || max1_c == 0
                        || max1_c == w - 1
                    {
                        *s2n_val = 0.0;
                    } else {
                        let r_min = max1_r.saturating_sub(width);
                        let r_max = (max1_r + width).min(h - 1);
                        let c_min = max1_c.saturating_sub(width);
                        let c_max = (max1_c + width).min(w - 1);

                        let mut max2_val = f64::NEG_INFINITY;
                        let mut max2_r = 0;
                        let mut max2_c = 0;
                        for r in 0..h {
                            for c in 0..w {
                                if r >= r_min && r <= r_max && c >= c_min && c <= c_max {
                                    continue;
                                }
                                let v = win_slice[r * w + c];
                                if v > max2_val {
                                    max2_val = v;
                                    max2_r = r;
                                    max2_c = c;
                                }
                            }
                        }

                        let border2 = max2_r == 0 || max2_r == h - 1 || max2_c == 0 || max2_c == w - 1;
                        if max2_val <= 0.0 || (border2 && max2_val > 0.5 * max1_val) {
                            *s2n_val = 0.0;
                        } else {
                            let ratio = max1_val / max2_val;
                            *s2n_val = if ratio.is_nan() { 0.0 } else { ratio };
                        }
                    }
                } else if sig2noise_method == "peak2mean" {
                    if max1_val < 1e-3
                        || max1_r == 0
                        || max1_r == h - 1
                        || max1_c == 0
                        || max1_c == w - 1
                    {
                        max1_val = 0.0;
                    }

                    let sum: f64 = win_slice.iter().sum();
                    let mean = (sum / (h * w) as f64).abs();
                    if mean == 0.0 || mean.is_nan() {
                        *s2n_val = 0.0;
                    } else {
                        let ratio = max1_val / mean;
                        *s2n_val = if ratio.is_nan() { 0.0 } else { ratio };
                    }
                }
            });
    });

    Ok(s2n_vec.to_pyarray(py))
}

/// Slices an image into interrogation windows directly into a 3D contiguous array in parallel
/// Core sliding-window extraction: returns (n_windows, win_h, win_w) f64 array.
/// Validates inputs; no Python/GIL handling.
fn sliding_window_core(
    data: &numpy::ndarray::ArrayView2<f64>,
    window_size: (usize, usize),
    overlap: (usize, usize),
) -> PyResult<numpy::ndarray::Array3<f64>> {
    let img_h = data.shape()[0];
    let img_w = data.shape()[1];

    let (win_h, win_w) = window_size;
    let (ov_h, ov_w) = overlap;

    if win_h > img_h || win_w > img_w {
        return Err(PyValueError::new_err(format!(
            "Window size ({win_h}, {win_w}) exceeds image size ({img_h}, {img_w})"
        )));
    }
    if ov_h >= win_h || ov_w >= win_w {
        return Err(PyValueError::new_err(format!(
            "Overlap ({ov_h}, {ov_w}) must be smaller than window size ({win_h}, {win_w})"
        )));
    }

    let step_h = win_h - ov_h;
    let step_w = win_w - ov_w;

    let n_rows = (img_h - win_h) / step_h + 1;
    let n_cols = (img_w - win_w) / step_w + 1;
    let num_wins = n_rows * n_cols;

    let img_cow = to_c_contiguous_2d(data);
    let win_size_elems = win_h * win_w;
    let mut out_vec = vec![0.0f64; num_wins * win_size_elems];

    out_vec
        .par_chunks_mut(win_size_elems)
        .enumerate()
        .for_each(|(win_idx, win_buf)| {
            let r_idx = win_idx / n_cols;
            let c_idx = win_idx % n_cols;
            let y_start = r_idx * step_h;
            let x_start = c_idx * step_w;

            for wr in 0..win_h {
                let src_start = (y_start + wr) * img_w + x_start;
                let dst_start = wr * win_w;
                win_buf[dst_start..dst_start + win_w]
                    .copy_from_slice(&img_cow[src_start..src_start + win_w]);
            }
        });

    numpy::ndarray::Array3::from_shape_vec([num_wins, win_h, win_w], out_vec)
        .map_err(|e| PyValueError::new_err(format!("Reshape error: {e}")))
}

/// PyO3 wrapper for `sliding_window_core`.
#[pyfunction]
#[pyo3(signature = (image, window_size, overlap))]
fn sliding_window_array<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f64>,
    window_size: (usize, usize),
    overlap: (usize, usize),
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let img_view = image.as_array();
    let result = sliding_window_core(&img_view, window_size, overlap)?;
    Ok(result.to_pyarray(py))
}

/// Normalize interrogation windows to zero mean and unit variance per window.
/// Mirrors Python's normalize_intensity: converts to f64, copies, subtracts
/// mean over last two axes, divides by population std (zero std -> zero output).
/// Core logic: no Python/GIL handling.
fn normalize_intensity_core(view: &numpy::ndarray::ArrayView3<f64>) -> numpy::ndarray::Array3<f64> {
    let (n, h, w) = (view.shape()[0], view.shape()[1], view.shape()[2]);
    let win_size = h * w;
    let mut out_vec = vec![0.0f64; n * win_size];

    out_vec
        .par_chunks_mut(win_size)
        .enumerate()
        .for_each(|(win_idx, win_buf)| {
            let win_view = view.slice(numpy::ndarray::s![win_idx, .., ..]);

            // Compute mean over the window
            let sum: f64 = win_view.iter().sum();
            let mean = sum / win_size as f64;

            // Compute population standard deviation (ddof=0, like numpy default)
            let var: f64 = win_view
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / win_size as f64;
            let std = var.sqrt();

            if std > 0.0 {
                for ((i, j), &v) in win_view.indexed_iter() {
                    win_buf[i * w + j] = (v - mean) / std;
                }
            }
            // else: win_buf already zeros
        });

    numpy::ndarray::Array3::from_shape_vec([n, h, w], out_vec)
        .expect("normalize_intensity_core: reshape failed")
}

/// Normalize interrogation windows to zero mean and unit variance per window.
/// Mirrors Python's normalize_intensity: converts to f64, copies, subtracts
/// mean over last two axes, divides by population std (zero std -> zero output).
#[pyfunction]
#[pyo3(signature = (window, backend = "auto"))]
fn normalize_intensity<'py>(
    py: Python<'py>,
    window: PyReadonlyArray3<'py, f64>,
    backend: &str,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let _ = backend;
    let view = window.as_array();
    let (n, h, w) = (view.shape()[0], view.shape()[1], view.shape()[2]);
    let win_size = h * w;
    let mut out_vec = vec![0.0f64; n * win_size];

    py.detach(|| {
        out_vec
            .par_chunks_mut(win_size)
            .enumerate()
            .for_each(|(win_idx, win_buf)| {
                let win_view = view.slice(numpy::ndarray::s![win_idx, .., ..]);

                // Compute mean over the window
                let sum: f64 = win_view.iter().sum();
                let mean = sum / win_size as f64;

                // Compute population standard deviation (ddof=0, like numpy default)
                let var: f64 = win_view
                    .iter()
                    .map(|&v| {
                        let d = v - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / win_size as f64;
                let std = var.sqrt();

                if std > 0.0 {
                    for ((i, j), &v) in win_view.indexed_iter() {
                        win_buf[i * w + j] = (v - mean) / std;
                    }
                }
                // else: win_buf already zeros
            });
    });

    out_vec.to_pyarray(py).reshape([n, h, w])
}

/// 1D causal+anticausal cubic B-spline IIR prefilter with `nearest` (edge-replicated)
/// boundary conditions and 16-pixel analytical coefficient padding on each side.
/// (`|z1|^16 ≈ 7e-10 < f32::EPSILON`, matching SciPy `mode="nearest"` beyond `[-1, n]`.)
const BSPLINE_PAD: usize = 16;

fn spline_filter1d_pad16_f32(x: &[f32], out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n + 2 * BSPLINE_PAD);
    if n == 1 {
        out.fill(x[0]);
        return;
    }

    let z1: f32 = 3.0_f32.sqrt() - 2.0;
    let mut cp = vec![0.0_f32; n];
    cp[0] = x[0] / (1.0 - z1);
    for i in 1..n {
        cp[i] = x[i] + z1 * cp[i - 1];
    }

    let mut cm = vec![0.0_f32; n];
    let cp_inf = x[n - 1] / (1.0 - z1);
    cm[n - 1] = -z1 * (cp_inf / (1.0 - z1) + (cp[n - 1] - cp_inf) / (1.0 - z1 * z1));
    for i in (0..n - 1).rev() {
        cm[i] = z1 * (cm[i + 1] - cp[i]);
    }

    for (dst, &v) in out[BSPLINE_PAD..BSPLINE_PAD + n].iter_mut().zip(cm.iter()) {
        *dst = 6.0 * v;
    }

    let c0 = out[BSPLINE_PAD];
    let cn = out[BSPLINE_PAD + n - 1];
    let mut z1_pow = z1;
    for k in 1..=BSPLINE_PAD {
        out[BSPLINE_PAD - k] = x[0] + (c0 - x[0]) * z1_pow;
        out[BSPLINE_PAD - 1 + n + k] = x[n - 1] + (cn - x[n - 1]) * z1_pow;
        z1_pow *= z1;
    }
}

#[inline]
fn bspline_weights(t: f32) -> [f32; 4] {
    let omt = 1.0 - t;
    let s = 1.0_f32 / 6.0_f32;
    let t2 = t * t;
    let t3 = t2 * t;
    [
        omt * omt * omt * s,
        (3.0 * t3 - 6.0 * t2 + 4.0) * s,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * s,
        t3 * s,
    ]
}

#[allow(clippy::too_many_arguments)]
fn deform_image_2d_impl(
    frame: &[f32],
    h: usize,
    w: usize,
    coord_y: &[f32],
    coord_x: &[f32],
    out_h: usize,
    out_w: usize,
    order: usize,
) -> Result<Vec<f32>, String> {
    if h == 0 || w == 0 {
        return Err("frame must be non-empty".to_string());
    }
    if out_h == 0 || out_w == 0 {
        return Err("coordinate arrays must be non-empty".to_string());
    }
    if frame.len() != h * w {
        return Err("frame length mismatch".to_string());
    }
    if coord_y.len() != out_h * out_w || coord_x.len() != out_h * out_w {
        return Err("coordinate length mismatch".to_string());
    }
    if order != 1 && order != 3 {
        return Err(format!(
            "Unsupported interpolation order: {order}. Expected 1 or 3."
        ));
    }

    let mut out = vec![0.0_f32; out_h * out_w];

    if order == 1 {
        let max_y = (h - 1) as f32;
        let max_x = (w - 1) as f32;
        out.par_chunks_mut(out_w).enumerate().for_each(|(r, row_out)| {
            let row_off = r * out_w;
            for (c, dst) in row_out.iter_mut().enumerate() {
                let idx = row_off + c;
                let yy = coord_y[idx].clamp(0.0, max_y);
                let xx = coord_x[idx].clamp(0.0, max_x);
                let y0 = yy.floor() as usize;
                let x0 = xx.floor() as usize;
                let y1 = (y0 + 1).min(h - 1);
                let x1 = (x0 + 1).min(w - 1);
                let ty = yy - y0 as f32;
                let tx = xx - x0 as f32;

                let r0 = y0 * w;
                let r1 = y1 * w;
                let v0 = frame[r0 + x0] * (1.0 - tx) + frame[r0 + x1] * tx;
                let v1 = frame[r1 + x0] * (1.0 - tx) + frame[r1 + x1] * tx;
                *dst = v0 * (1.0 - ty) + v1 * ty;
            }
        });
        return Ok(out);
    }

    // order == 3: 2D separable cubic B-spline IIR prefilter + 4x4 evaluation
    let pad_w = w + 2 * BSPLINE_PAD;
    let pad_h = h + 2 * BSPLINE_PAD;

    let mut row_f = vec![0.0_f32; h * pad_w];
    row_f
        .par_chunks_mut(pad_w)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let src_row = &frame[r * w..(r + 1) * w];
            spline_filter1d_pad16_f32(src_row, dst_row);
        });

    let mut col_f = vec![0.0_f32; pad_w * pad_h];
    col_f
        .par_chunks_mut(pad_h)
        .enumerate()
        .for_each(|(c, dst_col)| {
            let col_in: Vec<f32> = row_f.chunks_exact(pad_w).map(|row| row[c]).collect();
            spline_filter1d_pad16_f32(&col_in, dst_col);
        });

    let mut c_pad = vec![0.0_f32; pad_h * pad_w];
    c_pad
        .par_chunks_mut(pad_w)
        .enumerate()
        .for_each(|(r, dst_row)| {
            for (c, dst) in dst_row.iter_mut().enumerate() {
                *dst = col_f[c * pad_h + r];
            }
        });

    let max_y = (h - 1) as f32 + 15.0;
    let max_x = (w - 1) as f32 + 15.0;
    out.par_chunks_mut(out_w).enumerate().for_each(|(r, row_out)| {
        let row_off = r * out_w;
        for (c, dst) in row_out.iter_mut().enumerate() {
            let idx = row_off + c;
            let yy = coord_y[idx].clamp(-15.0, max_y);
            let xx = coord_x[idx].clamp(-15.0, max_x);

            let (fy, ty) = if yy >= max_y {
                (h as isize + 13, 1.0_f32)
            } else {
                let f = yy.floor();
                (f as isize, yy - f)
            };
            let (fx, tx) = if xx >= max_x {
                (w as isize + 13, 1.0_f32)
            } else {
                let f = xx.floor();
                (f as isize, xx - f)
            };

            let iy0 = (fy + 15) as usize;
            let ix0 = (fx + 15) as usize;

            let wy = bspline_weights(ty);
            let wx = bspline_weights(tx);

            let mut acc = 0.0_f32;
            for (dy, &wy_val) in wy.iter().enumerate() {
                let row_base = (iy0 + dy) * pad_w + ix0;
                let row_acc = wx[0] * c_pad[row_base]
                    + wx[1] * c_pad[row_base + 1]
                    + wx[2] * c_pad[row_base + 2]
                    + wx[3] * c_pad[row_base + 3];
                acc += wy_val * row_acc;
            }
            *dst = acc;
        }
    });

    Ok(out)
}

/// Deforms a 2D f32 image using bilinear (order=1) or cubic B-spline (order=3)
/// interpolation with nearest-neighbor boundary clamping.
#[pyfunction]
#[pyo3(signature = (frame, coord_y, coord_x, order=3))]
fn deform_image_2d<'py>(
    py: Python<'py>,
    frame: PyReadonlyArray2<'py, f32>,
    coord_y: PyReadonlyArray2<'py, f32>,
    coord_x: PyReadonlyArray2<'py, f32>,
    order: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let frame_view = frame.as_array();
    let y_view = coord_y.as_array();
    let x_view = coord_x.as_array();

    let h = frame_view.shape()[0];
    let w = frame_view.shape()[1];
    let out_h = y_view.shape()[0];
    let out_w = y_view.shape()[1];

    if y_view.shape() != x_view.shape() {
        return Err(PyValueError::new_err(format!(
            "coord_y shape {:?} does not match coord_x shape {:?}",
            y_view.shape(),
            x_view.shape()
        )));
    }
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("frame must be non-empty"));
    }
    if out_h == 0 || out_w == 0 {
        return Err(PyValueError::new_err("coordinate arrays must be non-empty"));
    }
    if order != 1 && order != 3 {
        return Err(PyValueError::new_err(format!(
            "Unsupported interpolation order: {order}. Expected 1 or 3."
        )));
    }

    let frame_cow = to_c_contiguous_2d(&frame_view);
    let y_cow = to_c_contiguous_2d(&y_view);
    let x_cow = to_c_contiguous_2d(&x_view);

    let out = py
        .detach(|| {
            deform_image_2d_impl(
                &frame_cow,
                h,
                w,
                &y_cow,
                &x_cow,
                out_h,
                out_w,
                order,
            )
        })
        .map_err(PyValueError::new_err)?;

    let py_arr = out.to_pyarray(py).reshape([out_h, out_w])?;
    Ok(py_arr)
}

/// Core sig2noise for one correlation map. Returns 0.0 for failed peaks (NaN->0).
fn sig2noise_single(win_slice: &[f64], h: usize, w: usize, method: &str, width: usize) -> f64 {
    // First peak
    let mut max1_val = f64::NEG_INFINITY;
    let mut max1_r = 0;
    let mut max1_c = 0;
    for r in 0..h {
        for c in 0..w {
            let v = win_slice[r * w + c];
            if v > max1_val {
                max1_val = v;
                max1_r = r;
                max1_c = c;
            }
        }
    }

    if method == "peak2peak" {
        if max1_val < 1e-3 || max1_r == 0 || max1_r == h - 1 || max1_c == 0 || max1_c == w - 1 {
            return 0.0;
        }
        let r_min = max1_r.saturating_sub(width);
        let r_max = (max1_r + width).min(h - 1);
        let c_min = max1_c.saturating_sub(width);
        let c_max = (max1_c + width).min(w - 1);
        let mut max2_val = f64::NEG_INFINITY;
        let mut max2_r = 0;
        let mut max2_c = 0;
        for r in 0..h {
            for c in 0..w {
                if r >= r_min && r <= r_max && c >= c_min && c <= c_max {
                    continue;
                }
                let v = win_slice[r * w + c];
                if v > max2_val {
                    max2_val = v;
                    max2_r = r;
                    max2_c = c;
                }
            }
        }
        let border2 = max2_r == 0 || max2_r == h - 1 || max2_c == 0 || max2_c == w - 1;
        if max2_val <= 0.0 || (border2 && max2_val > 0.5 * max1_val) {
            0.0
        } else {
            let ratio = max1_val / max2_val;
            if ratio.is_nan() { 0.0 } else { ratio }
        }
    } else {
        // peak2mean
        let peak = if max1_val < 1e-3 || max1_r == 0 || max1_r == h - 1 || max1_c == 0 || max1_c == w - 1 {
            0.0
        } else {
            max1_val
        };
        let sum: f64 = win_slice.iter().sum();
        let mean = (sum / (h * w) as f64).abs();
        if mean == 0.0 || mean.is_nan() {
            0.0
        } else {
            let ratio = peak / mean;
            if ratio.is_nan() { 0.0 } else { ratio }
        }
    }
}

/// Core correlation + displacement + sig2noise on prepared window arrays.
/// `aa`, `bb` are already pre-normalized and (for extended search) masked.
/// Caller passes `extended_search` to choose output scaling.
#[allow(clippy::too_many_arguments)]
fn correlate_and_displace(
    aa: &numpy::ndarray::ArrayView3<f64>,
    bb: &numpy::ndarray::ArrayView3<f64>,
    is_linear: bool,
    normalized_correlation: bool,
    extended_search: bool,
    subpixel: SubpixelMethod,
    sig2noise_method: Option<&str>,
    width: usize,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (corr, corr_h, corr_w) = if is_linear {
        let full = fast_batch_cross_correlation_core(bb, aa)?;  // linear swaps order, like fft_correlate_images
        let out_h = full.shape()[1];
        let out_w = full.shape()[2];
        let in_h = aa.shape()[1];
        let in_w = aa.shape()[2];
        let r0 = (out_h - in_h) / 2;
        let c0 = (out_w - in_w) / 2;
        let num = full.shape()[0];
        let cw = in_h * in_w;
        let mut cropped = vec![0.0f64; num * cw];
        let full_view = full.view();
        let full_cow = to_c_contiguous(&full_view);
        let full_w = full.shape()[2];
        for win in 0..num {
            let fbase = win * out_h * full_w;
            let cbase = win * cw;
            for r in 0..in_h {
                let src = fbase + (r0 + r) * full_w + c0;
                let dst = cbase + r * in_w;
                cropped[dst..dst + in_w].copy_from_slice(&full_cow[src..src + in_w]);
            }
        }
        // linear output scaling: 1/(h*w) applied by caller path in Python; here apply if normalized
        let scale = if normalized_correlation { 1.0 / cw as f64 } else { 1.0 };
        for v in cropped.iter_mut() { *v *= scale; }
        let arr = numpy::ndarray::Array3::from_shape_vec([num, in_h, in_w], cropped)
            .map_err(|e| PyValueError::new_err(format!("Reshape error: {e}")))?;
        (arr, in_h, in_w)
    } else {
        // circular: output scaling 1/(h*w)^2 only when NOT extended search;
        // extended search pre-normalizes inputs and applies 1/(h*w) separately.
        let circular_normalized = normalized_correlation && !extended_search;
        let c = fft_correlate_circular_core(aa, bb, circular_normalized)?;
        let ch = c.shape()[1];
        let cw = c.shape()[2];
        (c, ch, cw)
    };

    // extended-search circular output scaling
    if !is_linear && extended_search && normalized_correlation {
        // handled below by scaling corr; easiest is to rescale u/v contribution...
        // We rescale the correlation map in place before peak finding.
    }

    let corr_num = corr.shape()[0];
    let corr_win = corr_h * corr_w;
    let corr_view = corr.view();
    let mut corr_cow = to_c_contiguous(&corr_view);
    if !is_linear && extended_search && normalized_correlation {
        let scale = 1.0 / corr_win as f64;
        for v in corr_cow.to_mut().iter_mut() { *v *= scale; }
    }
    let default_peak_i = (corr_h / 2) as f64;
    let default_peak_j = (corr_w / 2) as f64;

    let mut u_vec = vec![0.0f64; corr_num];
    let mut v_vec = vec![0.0f64; corr_num];
    u_vec.par_iter_mut().zip(v_vec.par_iter_mut()).enumerate().for_each(|(idx, (u, v))| {
        let slice = &corr_cow[idx * corr_win..(idx + 1) * corr_win];
        let (peak_i, peak_j) = subpixel_peak_position_2d(slice, corr_h, corr_w, subpixel);
        *u = peak_j - default_peak_j;
        *v = peak_i - default_peak_i;
    });

    let mut s2n_vec = vec![0.0f64; corr_num];
    if let Some(method) = sig2noise_method {
        s2n_vec.par_iter_mut().enumerate().for_each(|(idx, val)| {
            let slice = &corr_cow[idx * corr_win..(idx + 1) * corr_win];
            *val = sig2noise_single(slice, corr_h, corr_w, method, width);
        });
    } else {
        for v in s2n_vec.iter_mut() { *v = f64::NAN; }
    }

    Ok((u_vec, v_vec, s2n_vec))
}


// ----------------------------------------------------------------------------
// W4 (item 3): optional f32 correlation path.
// Separate f32 engine; correlation is computed in f32 (halved memory bandwidth,
// wider SIMD) and converted back to f64 for subpixel peak + sig2noise, so output
// u/v/s2n remain f64. Parity vs the f64 path is ~1e-4..1e-3, not bit-exact.
// ----------------------------------------------------------------------------

struct CircularEngine2Df32 {
    h: usize,
    w: usize,
    w_freq: usize,
    r2c_row: Arc<dyn RealToComplex<f32>>,
    c2r_row: Arc<dyn ComplexToReal<f32>>,
    c2c_col_fwd: Arc<dyn Fft<f32>>,
    c2c_col_inv: Arc<dyn Fft<f32>>,
}

struct CircularScratch32 {
    freq_a: Vec<Complex<f32>>,
    freq_b: Vec<Complex<f32>>,
    row_scratch_fwd: Vec<Complex<f32>>,
    col_scratch_fwd: Vec<Complex<f32>>,
    row_scratch_inv: Vec<Complex<f32>>,
    col_scratch_inv: Vec<Complex<f32>>,
    col_buf: Vec<Complex<f32>>,
    in_row_copy: Vec<f32>,
    temp_real: Vec<f32>,
}

impl CircularEngine2Df32 {
    fn new(h: usize, w: usize) -> Self {
        let mut real_planner = RealFftPlanner::<f32>::new();
        let r2c_row = real_planner.plan_fft_forward(w);
        let c2r_row = real_planner.plan_fft_inverse(w);
        let mut c2c_planner = FftPlanner::<f32>::new();
        let c2c_col_fwd = c2c_planner.plan_fft_forward(h);
        let c2c_col_inv = c2c_planner.plan_fft_inverse(h);
        Self { h, w, w_freq: w / 2 + 1, r2c_row, c2r_row, c2c_col_fwd, c2c_col_inv }
    }

    fn create_scratch(&self) -> CircularScratch32 {
        CircularScratch32 {
            freq_a: vec![Complex::new(0.0, 0.0); self.h * self.w_freq],
            freq_b: vec![Complex::new(0.0, 0.0); self.h * self.w_freq],
            row_scratch_fwd: self.r2c_row.make_scratch_vec(),
            col_scratch_fwd: vec![Complex::new(0.0, 0.0); self.c2c_col_fwd.get_inplace_scratch_len()],
            row_scratch_inv: self.c2r_row.make_scratch_vec(),
            col_scratch_inv: vec![Complex::new(0.0, 0.0); self.c2c_col_inv.get_inplace_scratch_len()],
            col_buf: vec![Complex::new(0.0, 0.0); self.h],
            in_row_copy: vec![0.0; self.w],
            temp_real: vec![0.0; self.h * self.w],
        }
    }

    fn correlate_pair(&self, window_a: &[f32], window_b: &[f32], out_slice: &mut [f32], normalized_correlation: bool, scratch: &mut CircularScratch32) {
        let h = self.h; let w = self.w; let w_freq = self.w_freq;
        for r in 0..h {
            scratch.in_row_copy.copy_from_slice(&window_a[r * w..(r + 1) * w]);
            let out_row = &mut scratch.freq_a[r * w_freq..(r + 1) * w_freq];
            let _ = self.r2c_row.process_with_scratch(&mut scratch.in_row_copy, out_row, &mut scratch.row_scratch_fwd);
        }
        for c in 0..w_freq { for r in 0..h { scratch.col_buf[r] = scratch.freq_a[r * w_freq + c]; }
            self.c2c_col_fwd.process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_fwd);
            for r in 0..h { scratch.freq_a[r * w_freq + c] = scratch.col_buf[r]; } }
        for r in 0..h {
            scratch.in_row_copy.copy_from_slice(&window_b[r * w..(r + 1) * w]);
            let out_row = &mut scratch.freq_b[r * w_freq..(r + 1) * w_freq];
            let _ = self.r2c_row.process_with_scratch(&mut scratch.in_row_copy, out_row, &mut scratch.row_scratch_fwd);
        }
        for c in 0..w_freq { for r in 0..h { scratch.col_buf[r] = scratch.freq_b[r * w_freq + c]; }
            self.c2c_col_fwd.process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_fwd);
            for r in 0..h { scratch.freq_b[r * w_freq + c] = scratch.col_buf[r]; } }
        for i in 0..(h * w_freq) { scratch.freq_a[i] = scratch.freq_a[i].conj() * scratch.freq_b[i]; }
        for c in 0..w_freq { for r in 0..h { scratch.col_buf[r] = scratch.freq_a[r * w_freq + c]; }
            self.c2c_col_inv.process_with_scratch(&mut scratch.col_buf, &mut scratch.col_scratch_inv);
            for r in 0..h { scratch.freq_a[r * w_freq + c] = scratch.col_buf[r]; } }
        for r in 0..h {
            let in_freq_row = &mut scratch.freq_a[r * w_freq..(r + 1) * w_freq];
            in_freq_row[0].im = 0.0;
            if w.is_multiple_of(2) { in_freq_row[w_freq - 1].im = 0.0; }
            let out_real_row = &mut scratch.temp_real[r * w..(r + 1) * w];
            let _ = self.c2r_row.process_with_scratch(in_freq_row, out_real_row, &mut scratch.row_scratch_inv);
        }
        let fft_norm = 1.0f32 / ((h * w) as f32);
        let scale = if normalized_correlation { fft_norm * fft_norm } else { fft_norm };
        let shift_r = h / 2; let shift_c = w / 2;
        for r in 0..h { let target_r = (r + shift_r) % h;
            for c in 0..w { let target_c = (c + shift_c) % w; out_slice[target_r * w + target_c] = scratch.temp_real[r * w + c] * scale; } }
    }
}

/// f32 correlation -> f64 correlation plane.
fn fft_correlate_circular_f32_core(
    aa: &numpy::ndarray::ArrayView3<f64>, bb: &numpy::ndarray::ArrayView3<f64>, normalized_correlation: bool,
) -> numpy::ndarray::Array3<f64> {
    let num_wins = aa.shape()[0]; let win_h = aa.shape()[1]; let win_w = aa.shape()[2]; let win_size = win_h * win_w;
    let engine = CircularEngine2Df32::new(win_h, win_w);
    let a: Vec<f32> = aa.iter().map(|&v| v as f32).collect();
    let b: Vec<f32> = bb.iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0f32; num_wins * win_size];
    out.par_chunks_exact_mut(win_size).enumerate().for_each_init(|| engine.create_scratch(), |scratch, (i, out_slice)| {
        let w_a = &a[i * win_size..(i + 1) * win_size]; let w_b = &b[i * win_size..(i + 1) * win_size];
        engine.correlate_pair(w_a, w_b, out_slice, normalized_correlation, scratch);
    });
    let out64: Vec<f64> = out.iter().map(|&v| v as f64).collect();
    numpy::ndarray::Array3::from_shape_vec([num_wins, win_h, win_w], out64).expect("f32 circular reshape failed")
}

fn correlate_and_displace_f32(
    aa: &numpy::ndarray::ArrayView3<f64>, bb: &numpy::ndarray::ArrayView3<f64>,
    normalized_correlation: bool, extended_search: bool, subpixel: SubpixelMethod, sig2noise_method: Option<&str>, width: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let circular_normalized = normalized_correlation && !extended_search;
    let corr = fft_correlate_circular_f32_core(aa, bb, circular_normalized);
    let corr_h = corr.shape()[1]; let corr_w = corr.shape()[2]; let corr_num = corr.shape()[0]; let corr_win = corr_h * corr_w;
    let corr_view = corr.view();
    let mut corr_cow = to_c_contiguous(&corr_view);
    if extended_search && normalized_correlation { let scale = 1.0 / corr_win as f64; for v in corr_cow.to_mut().iter_mut() { *v *= scale; } }
    let default_peak_i = (corr_h / 2) as f64; let default_peak_j = (corr_w / 2) as f64;
    let mut u_vec = vec![0.0f64; corr_num]; let mut v_vec = vec![0.0f64; corr_num];
    u_vec.par_iter_mut().zip(v_vec.par_iter_mut()).enumerate().for_each(|(idx, (u, v))| {
        let slice = &corr_cow[idx * corr_win..(idx + 1) * corr_win];
        let (peak_i, peak_j) = subpixel_peak_position_2d(slice, corr_h, corr_w, subpixel);
        *u = peak_j - default_peak_j; *v = peak_i - default_peak_i;
    });
    let mut s2n_vec = vec![0.0f64; corr_num];
    if let Some(method) = sig2noise_method {
        s2n_vec.par_iter_mut().enumerate().for_each(|(idx, val)| { let slice = &corr_cow[idx * corr_win..(idx + 1) * corr_win]; *val = sig2noise_single(slice, corr_h, corr_w, method, width); });
    } else { for v in s2n_vec.iter_mut() { *v = f64::NAN; } }
    (u_vec, v_vec, s2n_vec)
}

/// Fused extended_search_area_piv: single FFI call doing sliding windows,
/// masking, FFT correlation, subpixel displacement, and sig2noise.
///
/// Returns (u, v, sig2noise) as 2D (n_rows, n_cols) f64 arrays.
/// u,v are divided by dt; sig2noise is NaN-filled if sig2noise_method is None.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    frame_a, frame_b,
    window_size, overlap, search_area_size,
    dt = 1.0,
    correlation_method = "circular",
    subpixel_method = "gaussian",
    sig2noise_method = None,
    width = 2,
    normalized_correlation = false,
    precision = "f64",
))]
fn extended_search_area_piv_2d<'py>(
    py: Python<'py>,
    frame_a: PyReadonlyArray2<'py, f64>,
    frame_b: PyReadonlyArray2<'py, f64>,
    window_size: (usize, usize),
    overlap: (usize, usize),
    search_area_size: (usize, usize),
    dt: f64,
    correlation_method: &str,
    subpixel_method: &str,
    sig2noise_method: Option<&str>,
    width: usize,
    normalized_correlation: bool,
    precision: &str,
) -> PyResult<(PyF64Array2<'py>, PyF64Array2<'py>, PyF64Array2<'py>)> {
    let fa = frame_a.as_array();
    let fb = frame_b.as_array();

    let (win_h, win_w) = window_size;
    let (ov_h, ov_w) = overlap;
    let (sa_h, sa_w) = search_area_size;

    // Validation (matches Python)
    if ov_h >= sa_h || ov_w >= sa_w {
        return Err(PyValueError::new_err("Overlap has to be smaller than the search_area_size"));
    }
    if sa_h < win_h || sa_w < win_w {
        return Err(PyValueError::new_err("Search size cannot be smaller than the window_size"));
    }
    if fa.shape() != fb.shape() {
        return Err(PyValueError::new_err("Both frames must have the same shape."));
    }
    if sa_h > fa.shape()[0] || sa_w > fa.shape()[1] {
        return Err(PyValueError::new_err("window size cannot be larger than the image"));
    }

    let subpixel = SubpixelMethod::parse(subpixel_method).map_err(PyValueError::new_err)?;
    let is_linear = correlation_method == "linear";

    // Field shape: (img - search_area) // (search_area - overlap) + 1
    let step_h = sa_h - ov_h;
    let step_w = sa_w - ov_w;
    let n_rows = (fa.shape()[0] - sa_h) / step_h + 1;
    let n_cols = (fa.shape()[1] - sa_w) / step_w + 1;

    // Python tuple comparison: (sa_h, sa_w) > (win_h, win_w)
    let extended_search = sa_h > win_h || (sa_h == win_h && sa_w > win_w);

    let (mut u_vec, mut v_vec, s2n_vec) = py.detach(|| -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut aa = sliding_window_core(&fa, (sa_h, sa_w), (ov_h, ov_w))?;
        let mut bb = sliding_window_core(&fb, (sa_h, sa_w), (ov_h, ov_w))?;

        if extended_search {
            aa = normalize_intensity_core(&aa.view());
            bb = normalize_intensity_core(&bb.view());
            // mask aa: zero outside [pady, sa_h-pady) x [padx, sa_w-padx)
            let pady = (sa_h - win_h) / 2;
            let padx = (sa_w - win_w) / 2;
            let num = aa.shape()[0];
            for win in 0..num {
                for r in 0..sa_h {
                    for c in 0..sa_w {
                        let inside = r >= pady && r < (sa_h - pady) && c >= padx && c < (sa_w - padx);
                        if !inside { aa[[win, r, c]] *= 0.0; }
                    }
                }
            }
        } else if normalized_correlation {
            aa = normalize_intensity_core(&aa.view());
            bb = normalize_intensity_core(&bb.view());
        }

        // W4 item 3: optional f32 correlation (circular); outputs still f64.
        let use_f32 = (precision == "f32" || precision == "float32") && !is_linear;
        if use_f32 {
            let (u, v, s2n) = correlate_and_displace_f32(
                &aa.view(), &bb.view(),
                normalized_correlation, extended_search,
                subpixel, sig2noise_method, width,
            );
            Ok((u, v, s2n))
        } else {
            correlate_and_displace(
                &aa.view(), &bb.view(),
                is_linear, normalized_correlation, extended_search,
                subpixel, sig2noise_method, width,
            )
        }
    })?;

    let inv_dt = 1.0 / dt;
    for v in u_vec.iter_mut() { *v *= inv_dt; }
    for v in v_vec.iter_mut() { *v *= inv_dt; }

    let u_arr = u_vec.to_pyarray(py).reshape([n_rows, n_cols])?;
    let v_arr = v_vec.to_pyarray(py).reshape([n_rows, n_cols])?;
    let s2n_arr = s2n_vec.to_pyarray(py).reshape([n_rows, n_cols])?;
    Ok((u_arr, v_arr, s2n_arr))
}



/// PyO3 wrapper for `rect_bivariate_spline_3`.
#[pyfunction]
#[pyo3(signature = (y1, x1, z, gy, gx))]
fn rect_bivariate_spline<'py>(
    py: Python<'py>,
    y1: numpy::PyReadonlyArray1<f64>,
    x1: numpy::PyReadonlyArray1<f64>,
    z: PyReadonlyArray2<f64>,
    gy: numpy::PyReadonlyArray1<f64>,
    gx: numpy::PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let zview = z.as_array();
    let out = rect_bivariate_spline_3(
        y1.as_slice()?, x1.as_slice()?, &zview, gy.as_slice()?, gx.as_slice()?,
    );
    Ok(out.to_pyarray(py))
}

// ---- Phase 2: rect_bivariate_spline (s=0, kx=ky=3 == scipy CubicSpline tensor / RectBivariateSpline) ----

fn thomas_solve(lo: &[f64], di: &[f64], up: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = di.len();
    let mut cp = vec![0.0f64; n];
    let mut dp = vec![0.0f64; n];
    let mut out = vec![0.0f64; n];
    if n == 0 { return out; }
    cp[0] = if n > 1 { up[0] / di[0] } else { 0.0 };
    dp[0] = rhs[0] / di[0];
    for i in 1..n {
        let denom = di[i] - lo[i - 1] * cp[i - 1];
        cp[i] = if i + 1 < n { up[i] / denom } else { 0.0 };
        dp[i] = (rhs[i] - lo[i - 1] * dp[i - 1]) / denom;
    }
    out[n - 1] = dp[n - 1];
    for i in (0..n.saturating_sub(1)).rev() { out[i] = dp[i] - cp[i] * out[i + 1]; }
    out
}

fn solve3x3(a: &[[f64; 3]; 3], b: &[f64; 3]) -> [f64; 3] {
    let mut m = [a[0], a[1], a[2]];
    let mut v = *b;
    for col in 0..3 {
        let mut piv = col;
        for r in col + 1..3 { if m[r][col].abs() > m[piv][col].abs() { piv = r; } }
        m.swap(col, piv); v.swap(col, piv);
        let pv = m[col][col];
        for r in col + 1..3 {
            let f = m[r][col] / pv;
            for cc in col..3 { m[r][cc] -= f * m[col][cc]; }
            v[r] -= f * v[col];
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..3).rev() { let mut s = v[i]; for j in i + 1..3 { s -= m[i][j] * x[j]; } x[i] = s / m[i][i]; }
    x
}

struct PiecewiseCubic { knots: Vec<f64>, coef: Vec<[f64; 4]> }

impl PiecewiseCubic {
    fn eval(&self, xq: f64) -> f64 {
        let k = &self.knots;
        let m = k.len() - 1;
        let i = if xq <= k[0] { 0 } else if xq >= k[m] { m - 1 } else {
            let p = k.partition_point(|&v| v <= xq); (p - 1).clamp(0, m - 1)
        };
        let t = xq - k[i];
        let c = self.coef[i];
        c[0] * t * t * t + c[1] * t * t + c[2] * t + c[3]
    }
}

/// scipy.interpolate.CubicSpline (bc_type='not-a-knot', s=0).
fn cubic_spline_1d(x: &[f64], y: &[f64]) -> PiecewiseCubic {
    let n = x.len();
    let m = n - 1;
    let mut dx = vec![0.0f64; m];
    let mut slope = vec![0.0f64; m];
    for i in 0..m { dx[i] = x[i + 1] - x[i]; slope[i] = (y[i + 1] - y[i]) / dx[i]; }

    if n < 2 {
        return PiecewiseCubic { knots: x.to_vec(), coef: vec![] };
    }
    if n == 2 {
        return PiecewiseCubic { knots: x.to_vec(), coef: vec![[0.0, 0.0, slope[0], y[0]]] };
    }

    let s: Vec<f64> = if n == 3 {
        let a = [[1.0, 1.0, 0.0], [dx[1], 2.0 * (dx[0] + dx[1]), dx[0]], [0.0, 1.0, 1.0]];
        let rhs3 = [2.0 * slope[0], 3.0 * (dx[0] * slope[1] + dx[1] * slope[0]), 2.0 * slope[1]];
        solve3x3(&a, &rhs3).to_vec()
    } else {
        let mut lo = vec![0.0f64; n - 1];
        let mut di = vec![0.0f64; n];
        let mut up = vec![0.0f64; n - 1];
        let mut rhs = vec![0.0f64; n];
        for i in 1..n - 1 {
            di[i] = 2.0 * (dx[i - 1] + dx[i]);
            up[i] = dx[i - 1];
            lo[i - 1] = dx[i];
            rhs[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
        }
        // not-a-knot start
        di[0] = dx[1];
        up[0] = x[2] - x[0];
        let d0 = x[2] - x[0];
        rhs[0] = ((dx[0] + 2.0 * d0) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / d0;
        // not-a-knot end (scipy: dx[-1], dx[-2], slope[-1], slope[-2])
        di[n - 1] = dx[n - 2];
        lo[n - 2] = x[n - 1] - x[n - 3];
        let dn = x[n - 1] - x[n - 3];
        rhs[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3] + (2.0 * dn + dx[n - 2]) * dx[n - 3] * slope[n - 2]) / dn;
        thomas_solve(&lo, &di, &up, &rhs)
    };

    let mut coef = vec![[0.0f64; 4]; m];
    for i in 0..m {
        let t = (s[i] + s[i + 1] - 2.0 * slope[i]) / dx[i];
        coef[i] = [t / dx[i], (slope[i] - s[i]) / dx[i] - t, s[i], y[i]];
    }
    PiecewiseCubic { knots: x.to_vec(), coef }
}

/// scipy.interpolate.RectBivariateSpline(y1, x1, z, kx=3, ky=3, s=0)(gy, gx)
/// == tensor-product CubicSpline (not-a-knot) along axis0 then axis1.
fn rect_bivariate_spline_3(
    y1: &[f64], x1: &[f64], z: &numpy::ndarray::ArrayView2<f64>, gy: &[f64], gx: &[f64],
) -> numpy::ndarray::Array2<f64> {
    let n0 = z.shape()[0];
    let n1 = z.shape()[1];
    // Step 1: interp along axis 0 (rows) at gy, for each column j.
    let mut mid = vec![0.0f64; gy.len() * n1];
    for j in 0..n1 {
        let col: Vec<f64> = (0..n0).map(|i| z[[i, j]]).collect();
        let spl = cubic_spline_1d(y1, &col);
        for (k, &q) in gy.iter().enumerate() { mid[k * n1 + j] = spl.eval(q); }
    }
    // Step 2: interp along axis 1 (cols) at gx, for each row k.
    let mut out = numpy::ndarray::Array2::<f64>::zeros((gy.len(), gx.len()));
    for k in 0..gy.len() {
        let row: Vec<f64> = (0..n1).map(|j| mid[k * n1 + j]).collect();
        let spl = cubic_spline_1d(x1, &row);
        for (j, &q) in gx.iter().enumerate() { out[[k, j]] = spl.eval(q); }
    }
    out
}


#[pymodule]
fn openpiv_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fft_correlate_circular, m)?)?;
    m.add_function(wrap_pyfunction!(fast_batch_cross_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(fft_correlate_linear, m)?)?;
    m.add_function(wrap_pyfunction!(find_subpixel_peak_position, m)?)?;
    m.add_function(wrap_pyfunction!(batch_find_subpixel_peak_position, m)?)?;
    m.add_function(wrap_pyfunction!(batch_correlation_to_displacement, m)?)?;
    m.add_function(wrap_pyfunction!(local_norm_median_val, m)?)?;
    m.add_function(wrap_pyfunction!(sig2noise_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(sliding_window_array, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_intensity, m)?)?;
    m.add_function(wrap_pyfunction!(deform_image_2d, m)?)?;
    m.add_function(wrap_pyfunction!(extended_search_area_piv_2d, m)?)?;
    m.add_function(wrap_pyfunction!(rect_bivariate_spline, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deform_image_2d_constant_order1_and_order3() {
        let frame = vec![42.5_f32; 36];
        let coord_y = vec![-2.0_f32, 0.5, 2.75, 7.0];
        let coord_x = vec![-1.5_f32, 1.25, 3.5, 8.0];

        for order in [1_usize, 3_usize] {
            let out = deform_image_2d_impl(&frame, 6, 6, &coord_y, &coord_x, 2, 2, order)
                .expect("deform_image_2d_impl should succeed");
            for val in out {
                assert!(
                    (val - 42.5).abs() < 1e-4,
                    "order={order}: expected 42.5, got {val}"
                );
            }
        }
    }

    #[test]
    fn test_deform_image_2d_linear_ramp_order1_and_order3() {
        let h = 8_usize;
        let w = 8_usize;
        let mut frame = Vec::with_capacity(h * w);
        for r in 0..h {
            for c in 0..w {
                frame.push(2.0 * r as f32 + 3.0 * c as f32 + 1.0);
            }
        }

        let mut coord_y = Vec::new();
        let mut coord_x = Vec::new();
        let mut expected_linear = Vec::new();
        for r in 1..6 {
            for c in 1..6 {
                let yy = r as f32 + 0.35;
                let xx = c as f32 + 0.65;
                coord_y.push(yy);
                coord_x.push(xx);
                expected_linear.push(2.0 * yy + 3.0 * xx + 1.0);
            }
        }

        // Cubic B-spline interpolation with nearest boundary conditions does
        // not reproduce a linear ramp exactly near the edges. Reference values
        // below come from scipy.ndimage.map_coordinates(order=3, mode="nearest").
        let expected_cubic: [f32; 25] = [
            8.742753, 11.683641, 14.693733, 17.712477, 20.627413,
            10.686044, 13.626932, 16.637024, 19.655767, 22.570704,
            12.698539, 15.639427, 18.649519, 21.668262, 24.583199,
            14.705267, 17.646156, 20.656248, 23.674990, 26.589928,
            16.665860, 19.606747, 22.616840, 25.635582, 28.550518,
        ];

        for order in [1_usize, 3_usize] {
            let out = deform_image_2d_impl(&frame, h, w, &coord_y, &coord_x, 5, 5, order)
                .expect("deform_image_2d_impl should succeed");
            let reference: &[f32] = if order == 1 {
                expected_linear.as_slice()
            } else {
                &expected_cubic
            };
            for (got, exp) in out.iter().zip(reference.iter()) {
                assert!(
                    (got - exp).abs() < 1e-4,
                    "order={order}: expected {exp}, got {got}"
                );
            }
        }
    }

    #[test]
    fn test_deform_image_2d_out_of_bounds_clamping() {
        let h = 4_usize;
        let w = 4_usize;
        let frame: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let coord_y = vec![-5.0_f32, 10.0];
        let coord_x = vec![-5.0_f32, 10.0];

        let out1 = deform_image_2d_impl(&frame, h, w, &coord_y, &coord_x, 1, 2, 1)
            .expect("order=1 should succeed");
        assert!((out1[0] - 0.0).abs() < 1e-5);
        assert!((out1[1] - 15.0).abs() < 1e-5);

        let out3 = deform_image_2d_impl(&frame, h, w, &coord_y, &coord_x, 1, 2, 3)
            .expect("order=3 should succeed");
        assert!(out3[0].is_finite() && out3[1].is_finite());
        assert!((out3[0] - 0.0).abs() < 1.0);
        assert!((out3[1] - 15.0).abs() < 1.0);
    }

    #[test]
    fn test_deform_image_2d_invalid_order() {
        let frame = vec![1.0_f32; 4];
        let coord = vec![0.5_f32; 4];
        let err = deform_image_2d_impl(&frame, 2, 2, &coord, &coord, 2, 2, 2)
            .expect_err("order=2 should fail");
        assert!(err.contains("Unsupported interpolation order"));
    }

    #[test]
    fn test_deform_image_2d_order3_oob_tails() {
        let h = 4_usize;
        let w = 4_usize;
        let frame: Vec<f32> = (0..16).map(|v| (v * v) as f32).collect();
        let coord_y = vec![-1.2_f32, h as f32 + 0.25];
        let coord_x = vec![1.5_f32, 2.5_f32];

        let out = deform_image_2d_impl(&frame, h, w, &coord_y, &coord_x, 1, 2, 3)
            .expect("order=3 OOB tails should succeed");
        assert!(out[0].is_finite() && out[1].is_finite());

        // Compare against clamped-to-[-1, n] endpoints: analytical B-spline tails
        // oscillate beyond [-1, n], so y=-1.2 and y=h+0.25 must differ from y=-1.0 and y=h.
        let clamped_y = vec![-1.0_f32, h as f32];
        let out_clamped = deform_image_2d_impl(&frame, h, w, &clamped_y, &coord_x, 1, 2, 3)
            .expect("order=3 clamped should succeed");
        assert!((out[0] - out_clamped[0]).abs() > 1e-2);
        assert!((out[1] - out_clamped[1]).abs() > 1e-2);
    }
}
