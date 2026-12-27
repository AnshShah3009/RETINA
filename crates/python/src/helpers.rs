//! The one conversion layer between Python and RETINA.
//!
//! Every binding follows the same three steps:
//!
//! 1. **Read** the arguments with [`read`] (or [`Gray`], [`points`], [`matrix`],
//!    ...). This checks the type, dtype and shape and copies the data once.
//! 2. **Run** the Rust function inside [`run`], which releases the GIL, turns
//!    errors into exceptions and stops panics.
//! 3. **Write** the result with [`array1`], [`array2`], [`array_nd`] or
//!    [`Gray::write`]. The `Vec` is handed to NumPy, not copied.
//!
//! # Why inputs are copied, not borrowed
//!
//! The `numpy` crate can borrow an array (`PyReadonlyArray`), but its borrow
//! flags are only seen by other Rust extensions. Python code in another thread
//! can still write to the array while the GIL is released, which would be a data
//! race under a `&[T]` that Rust believes is constant. Clearing the array's
//! `writeable` flag does not help: views taken earlier stay writable. So the copy
//! happens while the GIL is held, and the work happens on data Rust owns.
//!
//! It costs one `memcpy` (0.1 to 0.2 ms for a 1080p gray image), and RETINA's image
//! functions take an owned `GrayImage` in any case.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};

use cv_core::tensor::{CpuTensor, TensorShape};
use cv_core::{ExtendedDistortion, FisheyeDistortion, Pose};
use image::{GrayImage, ImageBuffer, Luma, Pixel, Primitive, RgbImage};
use nalgebra::{Matrix4, Point, Point3, RealField, SMatrix, Vector3};
use numpy::ndarray::{Array1, Array2, ArrayD, IxDyn};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyArrayDyn,
    PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::Result;
use crate::fork::on_live_threads;

// ── Running Rust code ────────────────────────────────────────────────────────

/// Run `f` without the GIL and turn its error, or its panic, into an exception.
///
/// Arguments must be validated before this, with a message that names the
/// argument. A panic that still happens is a bug in RETINA, so it is reported as
/// `RuntimeError("<what>: internal error: ...")` and never as `PanicException`,
/// which `except Exception` does not catch.
pub fn run<T: Send>(
    py: Python<'_>,
    what: &str,
    f: impl FnOnce() -> Result<T> + Send,
) -> PyResult<T> {
    detached(py, what, || on_live_threads(f))
}

/// Like [`run`], with the state of an object that several Python threads may use.
///
/// Its class is `frozen` and keeps the state in a [`Mutex`]: a second thread then
/// waits for its turn. With `&mut self` it would get `RuntimeError: Already borrowed`,
/// because the borrow of PyO3 lasts as long as `f`, while other threads run.
/// The lock is taken without the GIL, so the two cannot block each other.
pub fn run_locked<S: Send, T: Send>(
    py: Python<'_>,
    what: &str,
    state: &Mutex<S>,
    f: impl FnOnce(&mut S) -> Result<T> + Send,
) -> PyResult<T> {
    detached(py, what, || {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = &mut *state;
        on_live_threads(|| f(state))
    })
}

fn detached<T: Send>(
    py: Python<'_>,
    what: &str,
    f: impl FnOnce() -> Result<T> + Send,
) -> PyResult<T> {
    match py.detach(|| catch_unwind(AssertUnwindSafe(f))) {
        Ok(result) => result.map_err(PyErr::from),
        Err(payload) => Err(PyRuntimeError::new_err(format!(
            "{what}: internal error: {}",
            panic_message(payload)
        ))),
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(s) => *s,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map_or("unknown panic", |s| s)
            .to_string(),
    }
}

// ── Scalars and options ──────────────────────────────────────────────────────

/// A `ValueError` of the form `"<argument>: <problem>"`.
pub fn value_error(name: &str, problem: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("{name}: {problem}"))
}

/// Return `value` when `ok`, otherwise `"<name>: expected <expected>, got <value>"`.
///
/// ```ignore
/// let k = require("k", k, k > 0, "a positive integer")?;
/// ```
pub fn require<T: std::fmt::Display>(
    name: &str,
    value: T,
    ok: bool,
    expected: &str,
) -> PyResult<T> {
    if ok {
        Ok(value)
    } else {
        Err(value_error(
            name,
            format!("expected {expected}, got {value}"),
        ))
    }
}

/// Return a scalar that must be finite and greater than zero.
pub fn positive<T: Copy + std::fmt::Display + Into<f64>>(name: &str, value: T) -> PyResult<T> {
    let v: f64 = value.into();
    require(name, value, v.is_finite() && v > 0.0, "a positive number")
}

/// Look a string option up in its table of allowed values.
pub fn choice<T: Copy>(name: &str, value: &str, options: &[(&str, T)]) -> PyResult<T> {
    options
        .iter()
        .find(|(key, _)| *key == value)
        .map(|&(_, v)| v)
        .ok_or_else(|| {
            let keys: Vec<String> = options.iter().map(|(key, _)| format!("'{key}'")).collect();
            value_error(
                name,
                format!("expected one of {}, got '{value}'", keys.join(", ")),
            )
        })
}

/// A `(width, height)` pair as OpenCV writes sizes; both must be positive.
pub fn size(name: &str, (width, height): (u32, u32)) -> PyResult<(u32, u32)> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > u64::from(u32::MAX) {
        return Err(value_error(
            name,
            format!("expected a positive (width, height), got ({width}, {height})"),
        ));
    }
    Ok((width, height))
}

/// Check that `count` items of `item_bytes` each can be allocated.
///
/// For results whose size the caller chooses. An allocation that fails inside a
/// Rust function is not a panic: it ends the process.
pub fn fits_in_memory(name: &str, count: usize, item_bytes: usize) -> PyResult<()> {
    let bytes = count.saturating_mul(item_bytes);
    let mut probe = Vec::<u8>::new();
    let reserved = probe.try_reserve_exact(bytes);
    // Without this the compiler may leave out an allocation that nobody uses.
    std::hint::black_box(&mut probe);
    reserved.map_err(|_| {
        PyMemoryError::new_err(format!(
            "{name}: the result does not fit into memory, it needs {bytes} bytes"
        ))
    })
}

// ── Reading arrays ───────────────────────────────────────────────────────────

/// An input array, copied out of Python in row-major order.
#[derive(Debug, Clone)]
pub struct Input<T> {
    pub data: Vec<T>,
    pub shape: Vec<usize>,
}

/// Whether `shape` matches `spec`, e.g. `(480, 640)` and `"(H, W) or (H, W, 3)"`.
///
/// A number must match exactly; a letter matches any length.
fn shape_matches(spec: &str, shape: &[usize]) -> bool {
    spec.split(" or ").any(|alternative| {
        let mut dims = alternative
            .trim_matches(|c| c == '(' || c == ')')
            .split(',')
            .map(str::trim)
            .filter(|d| !d.is_empty());
        shape.iter().all(|&len| {
            dims.next()
                .is_some_and(|d| d.parse::<usize>().map_or(true, |fixed| fixed == len))
        }) && dims.next().is_none()
    })
}

/// A shape as Python prints it: `(3,)`, `(480, 640)`.
fn show_shape(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", dims.join(", "))
        }
    }
}

/// Copy a NumPy array into Rust after checking its type, dtype and shape.
///
/// `shape` is the documentation *and* the check: `"(N, 3)"` or
/// `"(H, W) or (H, W, 3)"`. Any memory layout works: strided, Fortran-ordered,
/// read-only and unaligned arrays all arrive in row-major order. The dtype is
/// never converted; a wrong one is a `TypeError`, a wrong shape a `ValueError`.
pub fn read<T: Element + Copy>(
    name: &str,
    obj: &Bound<'_, PyAny>,
    shape: &str,
) -> PyResult<Input<T>> {
    let py = obj.py();
    let want = dtype::<T>(py);
    let Ok(untyped) = obj.cast::<PyUntypedArray>() else {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected a numpy.ndarray of dtype {want} and shape {shape}, got {}",
            obj.get_type().name()?
        )));
    };
    let got = untyped.dtype();
    if !got.is_equiv_to(&want) {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected dtype {want} and shape {shape}, got dtype {got} and shape {}; \
             convert it with .astype(numpy.{want})",
            show_shape(untyped.shape())
        )));
    }
    if !shape_matches(shape, untyped.shape()) {
        return Err(PyValueError::new_err(format!(
            "{name}: expected shape {shape}, got {}",
            show_shape(untyped.shape())
        )));
    }

    let mut array = obj.cast::<PyArrayDyn<T>>()?.clone();
    if !(array.is_aligned() && array.is_c_contiguous()) {
        // Rust may not even form a reference to unaligned elements, and it walks
        // strided ones far slower than NumPy, which makes an ordered copy here.
        array = array.call_method1("copy", ("C",))?.cast_into()?;
    }
    let shape = array.shape().to_vec();
    let view = array
        .try_readonly()
        .map_err(|e| PyRuntimeError::new_err(format!("{name}: {e}")))?;
    let data = view.as_slice()?.to_vec();
    Ok(Input { data, shape })
}

/// Like [`read`], for values that must be finite.
pub fn read_finite(name: &str, obj: &Bound<'_, PyAny>, shape: &str) -> PyResult<Input<f64>> {
    let input = read::<f64>(name, obj, shape)?;
    match input.data.iter().find(|v| !v.is_finite()) {
        Some(bad) => Err(value_error(
            name,
            format!("expected finite values, got {bad}"),
        )),
        None => Ok(input),
    }
}

/// Whether `obj` is an array of exactly this dtype, for functions that accept
/// more than one.
pub fn has_dtype<T: Element>(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyUntypedArray>()
        .is_ok_and(|a| a.dtype().is_equiv_to(&dtype::<T>(obj.py())))
}

/// An `(N, 3)` float32 array as points.
pub fn points(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Point3<f32>>> {
    let input = read::<f32>(name, obj, "(N, 3)")?;
    Ok(input
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&p| Point3::from(p))
        .collect())
}

/// An `(N, 3)` float32 array as vectors, one per point when `count` is given.
pub fn vectors(
    name: &str,
    obj: &Bound<'_, PyAny>,
    count: Option<usize>,
) -> PyResult<Vec<Vector3<f32>>> {
    let vectors: Vec<Vector3<f32>> = points(name, obj)?.into_iter().map(|p| p.coords).collect();
    if let Some(n) = count {
        same_length(name, vectors.len(), n)?;
    }
    Ok(vectors)
}

/// An `(N, 2)` float64 array of 2-D points.
pub fn points2(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 2]>> {
    let input = read::<f64>(name, obj, "(N, 2)")?;
    Ok(input.data.as_chunks::<2>().0.to_vec())
}

/// A float32 or float64 array, computed with as `f64`.
pub fn read_f64(name: &str, obj: &Bound<'_, PyAny>, shape: &str) -> PyResult<Input<f64>> {
    if has_dtype::<f32>(obj) {
        let input = read::<f32>(name, obj, shape)?;
        return Ok(Input {
            data: input.data.into_iter().map(f64::from).collect(),
            shape: input.shape,
        });
    }
    read::<f64>(name, obj, shape)
}

/// An `(N, D)` array of finite points, float32 or float64, computed with as `f64`.
pub fn points_f64<const D: usize>(
    name: &str,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Point<f64, D>>> {
    let points = points_or_nan(name, obj)?;
    finite(name, &points)?;
    Ok(points)
}

/// [`points_f64`] where a NaN marks a point that is missing.
pub fn points_or_nan<const D: usize>(
    name: &str,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Point<f64, D>>> {
    let data = read_f64(name, obj, &format!("(N, {D})"))?.data;
    let points = data.as_chunks::<D>().0.iter();
    Ok(points.map(|&p| Point::from(p)).collect())
}

/// Check that a per-item array has one row per item.
pub fn same_length(name: &str, got: usize, expected: usize) -> PyResult<()> {
    if got == expected {
        Ok(())
    } else {
        Err(value_error(
            name,
            format!("expected {expected} rows, one per item, got {got}"),
        ))
    }
}

/// A float64 matrix of fixed size, laid out as NumPy shows it.
///
/// Matrices and poses are float64 at every Python boundary, also where the Rust
/// function computes in `f32`, so that no caller has to know which one does.
pub fn matrix<const R: usize, const C: usize>(
    name: &str,
    obj: &Bound<'_, PyAny>,
) -> PyResult<SMatrix<f64, R, C>> {
    let input = read_finite(name, obj, &format!("({R}, {C})"))?;
    Ok(SMatrix::from_row_slice(&input.data))
}

/// A `(4, 4)` float64 rigid transform.
pub fn pose(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Pose> {
    to_pose(&matrix::<4, 4>(name, obj)?).map_err(|e| value_error(name, e))
}

/// An `(N, 4, 4)` float64 array of rigid transforms.
pub fn poses(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Pose>> {
    let data = read::<f64>(name, obj, "(N, 4, 4)")?.data;
    let poses = data.as_chunks::<16>().0.iter().enumerate();
    poses
        .map(|(i, m)| {
            to_pose(&Matrix4::from_row_slice(m))
                .map_err(|e| value_error(name, format!("transform {i}: {e}")))
        })
        .collect()
}

fn to_pose(m: &Matrix4<f64>) -> std::result::Result<Pose, String> {
    if !m.iter().all(|v| v.is_finite()) {
        return Err("expected finite values".into());
    }
    if m.row(3) != nalgebra::RowVector4::new(0.0, 0.0, 0.0, 1.0) {
        return Err("expected [0, 0, 0, 1] as the last row".into());
    }
    Pose::try_new(
        m.fixed_view::<3, 3>(0, 0).into(),
        m.fixed_view::<3, 1>(0, 3).into(),
    )
}

/// The `[fx, fy, cx, cy]` of a `(3, 3)` float64 pinhole camera matrix.
pub fn pinhole(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<[f64; 4]> {
    let k = matrix::<3, 3>(name, obj)?;
    let zeros = [k[(0, 1)], k[(1, 0)], k[(2, 0)], k[(2, 1)]];
    if zeros != [0.0; 4] || k[(2, 2)] != 1.0 || k[(0, 0)] <= 0.0 || k[(1, 1)] <= 0.0 {
        return Err(value_error(
            name,
            "expected [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] with positive fx and fy",
        ));
    }
    Ok([k[(0, 0)], k[(1, 1)], k[(0, 2)], k[(1, 2)]])
}

/// The lens with these coefficients of OpenCV.
pub fn lens(name: &str, coefficients: &Bound<'_, PyAny>, fisheye: bool) -> PyResult<cv_slam::Lens> {
    if fisheye {
        return Ok(fisheye_lens(name, coefficients)?.into());
    }
    Ok(perspective_lens(name, coefficients)?.into())
}

/// The lens with these coefficients of OpenCV's perspective model.
pub fn perspective_lens(
    name: &str,
    coefficients: &Bound<'_, PyAny>,
) -> PyResult<ExtendedDistortion> {
    let c = read::<f64>(name, coefficients, "(N,)")?.data;
    ExtendedDistortion::from_slice(&c).map_err(|e| value_error(name, e.to_string()))
}

/// The lens with these four coefficients of OpenCV's `fisheye` model.
pub fn fisheye_lens(name: &str, coefficients: &Bound<'_, PyAny>) -> PyResult<FisheyeDistortion> {
    let c = read::<f64>(name, coefficients, "(N,)")?.data;
    match c[..] {
        [k1, k2, k3, k4] if c.iter().all(|v| v.is_finite()) => {
            Ok(FisheyeDistortion::new(k1, k2, k3, k4))
        }
        _ => Err(value_error(
            name,
            "a fisheye lens has 4 finite coefficients",
        )),
    }
}

/// Refuse points with a NaN or infinite coordinate, where the Rust function
/// cannot give them a meaning.
pub fn finite<T: RealField, const D: usize>(name: &str, points: &[Point<T, D>]) -> PyResult<()> {
    match points.iter().position(|p| !p.iter().all(|v| v.is_finite())) {
        Some(i) => Err(value_error(
            name,
            format!("expected finite coordinates, but row {i} is not"),
        )),
        None => Ok(()),
    }
}

/// Non-negative integer indices (int64), as `usize`.
pub fn indices(name: &str, obj: &Bound<'_, PyAny>, shape: &str) -> PyResult<Vec<usize>> {
    read::<i64>(name, obj, shape)?
        .data
        .into_iter()
        .map(|i| {
            usize::try_from(i)
                .map_err(|_| value_error(name, format!("expected non-negative indices, got {i}")))
        })
        .collect()
}

// ── Writing arrays ───────────────────────────────────────────────────────────

/// A 1-D array that takes over `data`.
pub fn array1<T: Element>(py: Python<'_>, data: Vec<T>) -> Bound<'_, PyArray1<T>> {
    Array1::from_vec(data).into_pyarray(py)
}

/// An `(N, cols)` array that takes over row-major `data`.
pub fn array2<T: Element>(
    py: Python<'_>,
    data: Vec<T>,
    cols: usize,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    let rows = data.len().checked_div(cols).unwrap_or(0);
    Array2::from_shape_vec((rows, cols), data)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyRuntimeError::new_err(format!("result does not fit {cols} columns: {e}")))
}

/// An array of any rank that takes over row-major `data`.
pub fn array_nd<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    ArrayD::from_shape_vec(IxDyn(shape), data)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| {
            PyRuntimeError::new_err(format!(
                "result does not have shape {}: {e}",
                show_shape(shape)
            ))
        })
}

/// An `(N, D)` array from fixed-size rows.
pub fn rows<T: Element + Copy, const D: usize>(
    py: Python<'_>,
    rows: impl IntoIterator<Item = [T; D]>,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    array2(py, rows.into_iter().collect::<Vec<_>>().into_flattened(), D)
}

/// Indices as the int64 array NumPy uses for indexing.
pub fn index_array(
    py: Python<'_>,
    indices: impl IntoIterator<Item = usize>,
) -> Bound<'_, PyArray1<i64>> {
    array1(py, indices.into_iter().map(|i| i as i64).collect())
}

/// A matrix as float64, laid out as NumPy shows it.
pub fn matrix_to_py<'py, T, const R: usize, const C: usize>(
    py: Python<'py>,
    m: &SMatrix<T, R, C>,
) -> PyResult<Bound<'py, PyArray2<f64>>>
where
    T: nalgebra::Scalar + Copy + Into<f64>,
{
    // nalgebra stores columns first; iterate the transpose to emit rows.
    array2(py, m.transpose().iter().map(|&v| v.into()).collect(), C)
}

/// Poses as (N, 4, 4) float64, laid out as NumPy shows them.
pub fn poses_to_py(
    py: Python<'_>,
    poses: impl IntoIterator<Item = Matrix4<f64>>,
) -> PyResult<Bound<'_, PyArray3<f64>>> {
    let data: Vec<f64> = poses
        .into_iter()
        .flat_map(|pose| <[[f64; 4]; 4]>::from(pose.transpose()))
        .flatten()
        .collect();
    let count = data.len() / 16;
    array1(py, data).reshape([count, 4, 4])
}

// ── Images ───────────────────────────────────────────────────────────────────

/// The `(height, width)` of an image shape, refusing empty and oversized images.
pub fn image_size(name: &str, shape: &[usize]) -> PyResult<(u32, u32)> {
    let fits = |n: usize| u32::try_from(n).ok().filter(|&n| n > 0);
    match (fits(shape[0]), fits(shape[1])) {
        (Some(h), Some(w)) if u64::from(h) * u64::from(w) <= u64::from(u32::MAX) => Ok((h, w)),
        _ => Err(value_error(
            name,
            format!(
                "expected a non-empty image of at most 2**32 - 1 pixels, got shape {}",
                show_shape(shape)
            ),
        )),
    }
}

/// An image of pixels `P`: `(H, W)` or `(H, W, 1)` for one channel, else `(H, W, C)`.
///
/// It remembers whether it had an axis for the channels, so [`Picture::write`]
/// gives the result the same number of dimensions.
pub struct Picture<P: Pixel> {
    pub image: ImageBuffer<P, Vec<P::Subpixel>>,
    channel_axis: bool,
}

/// A single-channel uint8 image, `(H, W)` or `(H, W, 1)`.
pub type Gray = Picture<Luma<u8>>;

impl<P> Picture<P>
where
    P: Pixel<Subpixel: Element + Copy + Send + Sync> + Send + Sync,
{
    pub fn read(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let shape = match P::CHANNEL_COUNT {
            1 => "(H, W) or (H, W, 1)".to_owned(),
            n => format!("(H, W, {n})"),
        };
        let input = read::<P::Subpixel>(name, obj, &shape)?;
        let (h, w) = image_size(name, &input.shape)?;
        let image = ImageBuffer::from_raw(w, h, input.data)
            .ok_or_else(|| value_error(name, "the buffer does not match its shape"))?;
        Ok(Self {
            image,
            channel_axis: input.shape.len() == 3,
        })
    }

    /// Read a second image that must have the size of this one.
    pub fn read_same_size(&self, name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = Self::read(name, obj)?;
        if other.image.dimensions() != self.image.dimensions() {
            return Err(value_error(
                name,
                format!(
                    "expected shape ({}, {}) like the first image, got ({}, {})",
                    self.image.height(),
                    self.image.width(),
                    other.image.height(),
                    other.image.width()
                ),
            ));
        }
        Ok(other)
    }

    /// `out` as an array with the number of dimensions this input had.
    pub fn write<'py>(
        &self,
        py: Python<'py>,
        out: ImageBuffer<P, Vec<P::Subpixel>>,
    ) -> PyResult<Bound<'py, PyArrayDyn<P::Subpixel>>> {
        let (h, w) = (out.height() as usize, out.width() as usize);
        let shape = [h, w, usize::from(P::CHANNEL_COUNT)];
        let axes = if self.channel_axis { 3 } else { 2 };
        array_nd(py, out.into_raw(), &shape[..axes])
    }

    /// Run an image-to-image function on this image: the whole binding of a
    /// filter.
    pub fn filter<'py>(
        self,
        py: Python<'py>,
        what: &str,
        f: impl FnOnce(&ImageBuffer<P, Vec<P::Subpixel>>) -> Result<ImageBuffer<P, Vec<P::Subpixel>>>
        + Send,
    ) -> PyResult<Bound<'py, PyArrayDyn<P::Subpixel>>> {
        let out = run(py, what, || f(&self.image))?;
        self.write(py, out)
    }
}

/// What an array of an image holds, for functions that take many kinds.
pub struct PixelKind {
    /// Bytes per sample: 1 for uint8, 2 for uint16, 4 for float32.
    pub sample_bytes: usize,
    pub rgb: bool,
}

impl PixelKind {
    pub fn of(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        const WANT: &str =
            "dtype uint8, uint16 or float32 and shape (H, W), (H, W, 1) or (H, W, 3)";
        let Ok(array) = obj.cast::<PyUntypedArray>() else {
            return Err(PyTypeError::new_err(format!(
                "{name}: expected a numpy.ndarray of {WANT}, got {}",
                obj.get_type().name()?
            )));
        };
        let sample_bytes = if has_dtype::<u8>(obj) {
            1
        } else if has_dtype::<u16>(obj) {
            2
        } else if has_dtype::<f32>(obj) {
            4
        } else {
            return Err(PyTypeError::new_err(format!(
                "{name}: expected {WANT}, got dtype {} and shape {}",
                array.dtype(),
                show_shape(array.shape())
            )));
        };
        let rgb = match array.shape() {
            [_, _] | [_, _, 1] => false,
            [_, _, 3] => true,
            shape => {
                return Err(value_error(
                    name,
                    format!(
                        "expected shape (H, W), (H, W, 1) or (H, W, 3), got {}",
                        show_shape(shape)
                    ),
                ));
            }
        };
        Ok(PixelKind { sample_bytes, rgb })
    }
}

/// `value` as a sample of an image, for arguments such as a border or a threshold.
pub fn sample<T: Primitive + std::fmt::Debug>(name: &str, value: f64) -> PyResult<T> {
    let whole = <T as num_traits::NumCast>::from(0.5) == Some(T::zero());
    match <T as num_traits::NumCast>::from(value) {
        Some(sample) if !whole || value.fract() == 0.0 => Ok(sample),
        _ => Err(value_error(
            name,
            format!(
                "expected a whole number from {:?} to {:?} like the pixels, got {value}",
                T::DEFAULT_MIN_VALUE,
                T::DEFAULT_MAX_VALUE
            ),
        )),
    }
}

/// Run `$body`, which gives a `PyResult` of an array, with `$P` as the pixel type
/// of the image `$obj`. It looks like a closure so that rustfmt formats it.
#[macro_export]
macro_rules! with_pixel {
    ($name:expr, $obj:expr, |$P:ident| $body:expr) => {{
        let kind = $crate::helpers::PixelKind::of($name, $obj)?;
        macro_rules! with {
            ($pixel:ty) => {{
                type $P = $pixel;
                let result: ::pyo3::PyResult<_> = $body;
                result.map(::pyo3::Bound::into_any)
            }};
        }
        match (kind.sample_bytes, kind.rgb) {
            (1, false) => with!(::image::Luma<u8>),
            (1, true) => with!(::image::Rgb<u8>),
            (2, false) => with!(::image::Luma<u16>),
            (2, true) => with!(::image::Rgb<u16>),
            (_, false) => with!(::image::Luma<f32>),
            (_, true) => with!(::image::Rgb<f32>),
        }
    }};
}

/// A gray image as a fresh `(H, W)` array.
pub fn gray_to_py(py: Python<'_>, image: GrayImage) -> PyResult<Bound<'_, PyArray2<u8>>> {
    let w = image.width() as usize;
    array2(py, image.into_raw(), w)
}

/// Read an `(H, W, 3)` uint8 image.
pub fn read_rgb(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<RgbImage> {
    let input = read::<u8>(name, obj, "(H, W, 3)")?;
    let (h, w) = image_size(name, &input.shape)?;
    RgbImage::from_raw(w, h, input.data)
        .ok_or_else(|| value_error(name, "the buffer does not match its shape"))
}

/// An RGB image as an `(H, W, 3)` array.
pub fn rgb_to_py(py: Python<'_>, image: RgbImage) -> PyResult<Bound<'_, PyArrayDyn<u8>>> {
    let shape = [image.height() as usize, image.width() as usize, 3];
    array_nd(py, image.into_raw(), &shape)
}

/// An image as a RETINA tensor.
///
/// NumPy keeps channels last, `(H, W, C)`; `Tensor` keeps them first. This and
/// [`tensor_to_py`] are the only places that know.
pub fn read_tensor<T>(name: &str, obj: &Bound<'_, PyAny>, shape: &str) -> PyResult<CpuTensor<T>>
where
    T: Element + Copy + Default + std::fmt::Debug + 'static,
{
    let input = read::<T>(name, obj, shape)?;
    image_size(name, &input.shape)?;
    let (h, w) = (input.shape[0], input.shape[1]);
    let c = input.shape.get(2).copied().unwrap_or(1);
    let data = if c == 1 {
        input.data
    } else {
        (0..c)
            .flat_map(|ch| input.data[ch..].iter().step_by(c).copied())
            .collect()
    };
    CpuTensor::from_vec(data, TensorShape::new(c, h, w)).map_err(|e| value_error(name, e))
}

/// A tensor as an image array: `(H, W)` when `ndim` is 2, else `(H, W, C)`.
pub fn tensor_to_py<'py, T>(
    py: Python<'py>,
    tensor: &CpuTensor<T>,
    ndim: usize,
) -> PyResult<Bound<'py, PyArrayDyn<T>>>
where
    T: Element + Copy + Default + std::fmt::Debug + 'static,
{
    let (c, h, w) = tensor.shape.chw();
    let planes = tensor.as_slice().map_err(crate::errors::Error::from)?;
    if c == 1 && ndim == 2 {
        return array_nd(py, planes.to_vec(), &[h, w]);
    }
    let data = (0..h * w)
        .flat_map(|i| (0..c).map(move |ch| planes[ch * h * w + i]))
        .collect();
    array_nd(py, data, &[h, w, c])
}

#[cfg(test)]
mod tests {
    use super::{shape_matches, show_shape};

    #[test]
    fn shape_specs_match_like_their_documentation_reads() {
        assert!(shape_matches("(N, 3)", &[0, 3]));
        assert!(!shape_matches("(N, 3)", &[3]));
        assert!(!shape_matches("(N, 3)", &[5, 2]));
        assert!(!shape_matches("(N, 3)", &[5, 3, 1]));
        assert!(shape_matches("(N,)", &[7]));
        assert!(!shape_matches("(N,)", &[7, 1]));
        assert!(shape_matches("(4, 4)", &[4, 4]));

        let image = "(H, W) or (H, W, 3)";
        assert!(shape_matches(image, &[2, 5]));
        assert!(shape_matches(image, &[2, 5, 3]));
        assert!(!shape_matches(image, &[2, 5, 4]));
        assert!(!shape_matches(image, &[]));
    }

    #[test]
    fn shapes_print_as_python_tuples() {
        assert_eq!(show_shape(&[3]), "(3,)");
        assert_eq!(show_shape(&[480, 640]), "(480, 640)");
        assert_eq!(show_shape(&[]), "()");
    }
}
