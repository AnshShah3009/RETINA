//! Motion in images: optical flow, alignment, moving objects (cv-video).

use std::sync::Mutex;

use cv_core::{CpuTensor, TensorShape};
use cv_runtime::RuntimeRunner;
use cv_video::{
    BoundingBox, DynamicKalmanFilter, EccMotion, EccParams, Farneback, KcfConfig, KcfTracker,
    LucasKanade, MosseTracker, mog2::Mog2,
};
use image::GrayImage;
use nalgebra::{DMatrix, DVector};
use numpy::{PyArray1, PyArray2, PyArrayDyn};
use pyo3::prelude::*;

use crate::errors::{Error, Result};
use crate::helpers::{
    Gray, array_nd, array1, array2, choice, matrix, matrix_to_py, points_or_nan, positive,
    read_f64, read_tensor, require, run, run_locked, tensor_to_py, value_error,
};
use crate::runtime::runner;

/// Follow points from one image to the next, `cv2.calcOpticalFlowPyrLK`.
///
/// Args:
///     previous, next: (H, W) uint8 images of one size.
///     points: (N, 2) pixels (x, y) in `previous`. NaN stays NaN, so that results can go in again.
///     window_size: side of the square around a point that is compared, odd.
///     levels: number of pyramid levels, each half as large as the one before. More levels find
///         larger motions.
///     max_iterations: most steps on each level.
///     epsilon: a level is done when a step is shorter than this many pixels.
///
/// Returns:
///     The (N, 2) float64 pixels in `next`, NaN for lost points, and an (N,) bool array that is
///     False for them. A point is lost when it leaves the image or has too little texture. A
///     point that was hidden is not noticed: to find those, follow the results back to
///     `previous` and compare.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> y, x = np.mgrid[:80, :100]
///     >>> view = lambda x: (128 + 60 * np.sin(x / 5) * np.cos(y / 6)).astype(np.uint8)
///     >>> points, found = video.track_points(view(x), view(x - 2.5), np.array([[50.0, 40.0]]))
///     >>> bool(found[0]), points.round(1).tolist()
///     (True, [[52.5, 40.0]])
#[pyfunction]
#[pyo3(signature = (
    previous, next, points, window_size=21, levels=3, max_iterations=30, epsilon=0.01
))]
#[allow(clippy::too_many_arguments)]
fn track_points<'py>(
    py: Python<'py>,
    previous: &Bound<'py, PyAny>,
    next: &Bound<'py, PyAny>,
    points: &Bound<'py, PyAny>,
    window_size: usize,
    levels: usize,
    max_iterations: usize,
    epsilon: f32,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<bool>>)> {
    let previous = Gray::read("previous", previous)?;
    let next = previous.read_same_size("next", next)?;
    let points: Vec<(f32, f32)> = points_or_nan::<2>("points", points)?
        .iter()
        .map(|p| (p.x as f32, p.y as f32))
        .collect();
    let odd = window_size % 2 == 1 && (3..=1001).contains(&window_size);
    let tracker = LucasKanade {
        window_size: require(
            "window_size",
            window_size,
            odd,
            "an odd number from 3 to 1001",
        )?,
        pyramid_levels: pyramid_levels(levels)?,
        max_iterations: positive_count("max_iterations", max_iterations)?,
        epsilon: positive("epsilon", epsilon)?,
    };
    let found = run(py, "track_points", || {
        Ok(tracker.track_points(&previous.image, &next.image, &points))
    })?;
    let place =
        |p: &Option<(f32, f32)>| p.map_or([f64::NAN; 2], |(x, y)| [f64::from(x), f64::from(y)]);
    Ok((
        array2(py, found.iter().flat_map(place).collect(), 2)?,
        array1(py, found.iter().map(Option::is_some).collect()),
    ))
}

fn pyramid_levels(levels: usize) -> PyResult<usize> {
    require("levels", levels, (1..=16).contains(&levels), "1 to 16")
}

fn positive_count(name: &str, count: usize) -> PyResult<usize> {
    require(name, count, count > 0, "a positive integer")
}

/// The motion of every pixel, `cv2.calcOpticalFlowFarneback`.
///
/// Args:
///     previous, next: (H, W) uint8 images of one size.
///     pyramid_scale: size of a pyramid level relative to the one before, between 0 and 1.
///     levels: number of pyramid levels.
///     window_size: side of the window that the motion is averaged over. A larger one is more
///         robust and blurs the borders of moving objects.
///     iterations: steps on each level.
///     poly_n: size of the neighbourhood that a polynomial is fitted to, odd and at least 3.
///     poly_sigma: standard deviation of the weights of that fit.
///
/// Returns:
///     (H, W, 2) float32: how far the content of each pixel moves in x and y.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> y, x = np.mgrid[:80, :100]
///     >>> view = lambda x: (128 + 60 * np.sin(x / 5) * np.cos(y / 6)).astype(np.uint8)
///     >>> flow = video.dense_flow(view(x), view(x - 2.0))
///     >>> flow.shape, bool(np.abs(flow[40, 50] - (2, 0)).max() < 0.1)
///     ((80, 100, 2), True)
#[pyfunction]
#[pyo3(signature = (
    previous, next, pyramid_scale=0.5, levels=3, window_size=15, iterations=3, poly_n=5,
    poly_sigma=1.2
))]
#[allow(clippy::too_many_arguments)]
fn dense_flow<'py>(
    py: Python<'py>,
    previous: &Bound<'py, PyAny>,
    next: &Bound<'py, PyAny>,
    pyramid_scale: f32,
    levels: usize,
    window_size: usize,
    iterations: usize,
    poly_n: usize,
    poly_sigma: f32,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let previous = Gray::read("previous", previous)?;
    let next = previous.read_same_size("next", next)?;
    let method = Farneback {
        pyramid_scale,
        pyramid_levels: pyramid_levels(levels)?,
        window_size: positive_count("window_size", window_size)?,
        iterations: positive_count("iterations", iterations)?,
        poly_n: require("poly_n", poly_n, poly_n <= 101, "at most 101")?,
        poly_sigma,
    };
    method.validate().map_err(Error::from)?;
    let flow = run(py, "dense_flow", || {
        Ok(method.compute(&previous.image, &next.image)?)
    })?;
    let shape = [flow.height as usize, flow.width as usize, 2];
    let both = flow.u.iter().zip(&flow.v).flat_map(|(&u, &v)| [u, v]);
    array_nd(py, both.collect(), &shape)
}

const MOTIONS: &[(&str, EccMotion)] = &[
    ("translation", EccMotion::Translation),
    ("euclidean", EccMotion::Euclidean),
    ("affine", EccMotion::Affine),
    ("homography", EccMotion::Homography),
];

/// Find the transform between two images of one scene from all their pixels,
/// `cv2.findTransformECCMultiScale`.
///
/// Args:
///     reference, sample: (H, W) uint8. Their sizes, brightness and contrast may differ.
///     motion: "translation", "euclidean", "affine" or "homography".
///     initial: (3, 3) rough transform. Needed for motions beyond a few pixels on the smallest
///         pyramid level.
///     levels: number of pyramid levels, each half as large as the one before.
///     max_iterations: most steps on each level.
///     epsilon: a level is done when a step changes the correlation by less.
///     smooth: whether to blur each level a little.
///     reference_mask, sample_mask: uint8 of the size of their image; pixels at 0 do not count.
///
/// Returns:
///     The (3, 3) transform from pixels of the reference to pixels of the sample, and the
///     correlation of the aligned images, 1 for the same content. `imgproc.warp_perspective`
///     takes the inverse of the transform to lay the sample over the reference.
///
/// Raises:
///     RuntimeError: the images do not overlap or have too little in common.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> y, x = np.mgrid[:96, :128]
///     >>> view = lambda x: (128 + 50 * np.sin(x / 9) + 50 * np.cos(y / 7 + x / 20)).astype(np.uint8)
///     >>> transform, correlation = video.align_images(view(x), view(x - 5.5), "translation")
///     >>> transform[:2, 2].round(1).tolist(), correlation > 0.999
///     ([5.5, 0.0], True)
#[pyfunction]
#[pyo3(signature = (
    reference, sample, motion="affine", initial=None, levels=4, max_iterations=50, epsilon=1e-6,
    smooth=true, reference_mask=None, sample_mask=None
))]
#[allow(clippy::too_many_arguments)]
fn align_images<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    sample: &Bound<'py, PyAny>,
    motion: &str,
    initial: Option<&Bound<'py, PyAny>>,
    levels: usize,
    max_iterations: usize,
    epsilon: f64,
    smooth: bool,
    reference_mask: Option<&Bound<'py, PyAny>>,
    sample_mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, f64)> {
    let reference = Gray::read("reference", reference)?;
    let sample = Gray::read("sample", sample)?;
    let mask = |name: &str, image: &Gray, mask: Option<&Bound<'py, PyAny>>| {
        mask.map(|m| image.read_same_size(name, m)).transpose()
    };
    let reference_mask = mask("reference_mask", &reference, reference_mask)?;
    let sample_mask = mask("sample_mask", &sample, sample_mask)?;
    let initial = initial.map(|m| matrix::<3, 3>("initial", m)).transpose()?;
    let params = EccParams {
        motion: choice("motion", motion, MOTIONS)?,
        levels: pyramid_levels(levels)?,
        max_iterations: positive_count("max_iterations", max_iterations)?,
        epsilon: positive("epsilon", epsilon)?,
        smooth,
    };
    let found = run(py, "align_images", || {
        Ok(cv_video::find_transform_ecc(
            &reference.image,
            &sample.image,
            reference_mask.as_ref().map(|m| &m.image),
            sample_mask.as_ref().map(|m| &m.image),
            initial.as_ref(),
            &params,
        )?)
    })?;
    Ok((matrix_to_py(py, &found.transform)?, found.correlation))
}

/// Separates moving objects from the background, `cv2.createBackgroundSubtractorMOG2`.
///
/// Each pixel has a mixture of colours that it usually shows. What does not fit them is the
/// foreground. The camera must stand still.
///
/// Args:
///     history: over how many images the background is learned.
///     var_threshold: how unusual a pixel must be, as a squared number of standard deviations.
///     detect_shadows: whether to mark darker versions of the background with 127.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> subtractor = video.BackgroundSubtractor()
///     >>> empty = np.full((4, 4, 3), 90, np.uint8)
///     >>> for _ in range(20):
///     ...     mask = subtractor.apply(empty)
///     >>> empty[1, 2] = (250, 20, 20)
///     >>> np.argwhere(subtractor.apply(empty) == 255).tolist()
///     [[1, 2]]
#[pyclass(module = "cv_native.video", frozen)]
pub struct BackgroundSubtractor {
    /// The model lives on the device that was chosen when it was made.
    state: Mutex<(Mog2, RuntimeRunner)>,
}

#[pymethods]
impl BackgroundSubtractor {
    #[new]
    #[pyo3(signature = (history=500, var_threshold=16.0, detect_shadows=true))]
    fn new(
        py: Python<'_>,
        history: usize,
        var_threshold: f32,
        detect_shadows: bool,
    ) -> PyResult<Self> {
        let history = positive_count("history", history)?;
        let var_threshold = positive("var_threshold", var_threshold)?;
        let runner = run(py, "BackgroundSubtractor", runner)?;
        let model = Mog2::new(history, var_threshold, detect_shadows);
        Ok(Self {
            state: Mutex::new((model, runner)),
        })
    }

    /// Learn from an image and find its foreground.
    ///
    /// Args:
    ///     image: (H, W) or (H, W, 3) uint8. An image of another size starts anew.
    ///     learning_rate: from 0, which leaves the background as it is, to 1, which forgets all
    ///         earlier images. None takes it from the history.
    ///
    /// Returns:
    ///     (H, W) uint8: 255 for the foreground, 127 for shadows, 0 for the background.
    #[pyo3(signature = (image, learning_rate=None))]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        learning_rate: Option<f32>,
    ) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
        let image = read_tensor::<u8>("image", image, "(H, W) or (H, W, 3)")?;
        if let Some(rate) = learning_rate {
            let ok = (0.0..=1.0).contains(&rate);
            require("learning_rate", rate, ok, "0 to 1")?;
        }
        let mask = run_locked(
            py,
            "BackgroundSubtractor.apply",
            &self.state,
            |(model, runner)| {
                Ok(model.apply_ctx(&image, learning_rate.unwrap_or(-1.0), &runner.device()?)?)
            },
        )?;
        tensor_to_py(py, &mask, 2)
    }
}

/// Follows one object from image to image, given its box in the first one.
///
/// "kcf" (`cv2.TrackerKCF`) searches one box size around the last place and is the more robust
/// one. "mosse" (`cv2.legacy.TrackerMOSSE`) is faster and only finds objects that move by less than
/// about a seventh of their size. The size of the box stays the same.
///
/// Args:
///     image: (H, W) uint8, the first image.
///     box: (x, y, width, height) of the object in it.
///     method: "kcf" or "mosse".
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> y, x = np.mgrid[:120, :160]
///     >>> def view(left):
///     ...     image = (90 + 20 * np.sin(x / 11) * np.cos(y / 9)).astype(np.uint8)
///     ...     image[40:70, left:left + 30] = (128 + 100 * np.sin(x * y / 40)).astype(np.uint8)[:30, :30]
///     ...     return image
///     >>> tracker = video.ObjectTracker(view(50), (50, 40, 30, 30))
///     >>> tracker.update(view(56))
///     (56.0, 40.0, 30.0, 30.0)
///     >>> tracker.update(np.zeros((120, 160), np.uint8)) is None
///     True
#[pyclass(module = "cv_native.video", frozen)]
pub struct ObjectTracker {
    inner: Mutex<Box<dyn Follow>>,
}

type Box4 = (f64, f64, f64, f64);

/// The trait object of cv-video under a name that the class does not take.
trait Follow: Send {
    fn follow(&mut self, frame: &CpuTensor<f32>) -> Option<Box4>;
}

impl<T: cv_video::ObjectTracker> Follow for T {
    fn follow(&mut self, frame: &CpuTensor<f32>) -> Option<Box4> {
        let found = self.update_tracker(frame)?;
        Some((found.x, found.y, found.width, found.height))
    }
}

fn as_floats(image: &GrayImage) -> Result<CpuTensor<f32>> {
    let shape = TensorShape::new(1, image.height() as usize, image.width() as usize);
    let values = image.as_raw().iter().map(|&v| f32::from(v)).collect();
    Ok(CpuTensor::from_vec(values, shape)?)
}

#[pymethods]
impl ObjectTracker {
    #[new]
    #[pyo3(signature = (image, r#box, method="kcf"))]
    fn new(py: Python<'_>, image: &Bound<'_, PyAny>, r#box: Box4, method: &str) -> PyResult<Self> {
        let image = Gray::read("image", image)?.image;
        let kcf = choice("method", method, &[("kcf", true), ("mosse", false)])?;
        let (x, y, width, height) = r#box;
        let (w, h) = (f64::from(image.width()), f64::from(image.height()));
        let fits = (1.0..=w).contains(&width) && (1.0..=h).contains(&height);
        let inside =
            (0.0..w).contains(&(x + width / 2.0)) && (0.0..h).contains(&(y + height / 2.0));
        if !(fits && inside) {
            let problem = format!(
                "expected (x, y, width, height) of an object in the {w}x{h} image, got {:?}",
                r#box
            );
            return Err(value_error("box", problem));
        }
        let start = BoundingBox::new(x, y, width, height);
        let inner = run(py, "ObjectTracker", || {
            let frame = as_floats(&image)?;
            Ok(if kcf {
                let mut tracker = KcfTracker::new(KcfConfig::default());
                tracker.init(&frame, start);
                Box::new(tracker) as Box<dyn Follow>
            } else {
                let mut tracker = MosseTracker::new(0.125);
                tracker.init(&frame, start);
                Box::new(tracker)
            })
        })?;
        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    /// Find the object in the next image.
    ///
    /// Args:
    ///     image: (H, W) uint8.
    ///
    /// Returns:
    ///     (x, y, width, height), or None if the object is lost. The search then goes on around
    ///     the last known place with the next image.
    fn update(&self, py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Option<Box4>> {
        let image = Gray::read("image", image)?.image;
        run_locked(py, "ObjectTracker.update", &self.inner, |tracker| {
            Ok(tracker.follow(&as_floats(&image)?))
        })
    }
}

/// Estimates a state from noisy measurements over time, `cv2.KalmanFilter`.
///
/// Args:
///     transition: (N, N) matrix that takes the state one step ahead.
///     measurement: (M, N) matrix from the state to what is measured.
///     process_noise: (N, N) covariance of what `transition` does not know.
///     measurement_noise: (M, M) covariance of a measurement.
///     control: (N, K) matrix from a control input to the state.
///     state: (N,) first state, 0 without it.
///     covariance: (N, N) covariance of the first state. 0 without it, as in OpenCV: the filter
///         then takes the first state for exact.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import video
///     >>> # A position that is measured, and a velocity that is not.
///     >>> filter = video.KalmanFilter(
///     ...     transition=np.array([[1.0, 1.0], [0.0, 1.0]]), measurement=np.array([[1.0, 0.0]]),
///     ...     process_noise=np.eye(2) * 1e-6, measurement_noise=np.eye(1) * 0.01,
///     ...     covariance=np.eye(2) * 100)
///     >>> for step in range(1, 20):
///     ...     prediction = filter.predict()
///     ...     state = filter.correct(np.array([3.0 * step]))
///     >>> state.round(2).tolist()
///     [57.0, 3.0]
#[pyclass(module = "cv_native.video", frozen)]
pub struct KalmanFilter {
    inner: Mutex<DynamicKalmanFilter>,
}

/// Reads a matrix whose size the other arguments fix.
fn sized(
    name: &str,
    obj: &Bound<'_, PyAny>,
    rows: usize,
    columns: usize,
) -> PyResult<DMatrix<f64>> {
    let input = read_f64(name, obj, "(rows, columns)")?;
    if input.shape != [rows, columns] {
        let problem = format!("expected shape ({rows}, {columns}), got {:?}", input.shape);
        return Err(value_error(name, problem));
    }
    Ok(DMatrix::from_row_slice(rows, columns, &input.data))
}

fn sized_vector(name: &str, obj: &Bound<'_, PyAny>, length: usize) -> PyResult<DVector<f64>> {
    let input = read_f64(name, obj, "(N,)")?;
    if input.data.len() != length {
        let problem = format!("expected {length} numbers, got {}", input.data.len());
        return Err(value_error(name, problem));
    }
    Ok(DVector::from_vec(input.data))
}

fn dynamic_to_py<'py>(
    py: Python<'py>,
    matrix: &DMatrix<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let data = matrix.transpose().as_slice().to_vec();
    array2(py, data, matrix.ncols())
}

#[pymethods]
impl KalmanFilter {
    #[new]
    #[pyo3(signature = (
        transition, measurement, process_noise, measurement_noise, control=None, state=None,
        covariance=None
    ))]
    fn new(
        transition: &Bound<'_, PyAny>,
        measurement: &Bound<'_, PyAny>,
        process_noise: &Bound<'_, PyAny>,
        measurement_noise: &Bound<'_, PyAny>,
        control: Option<&Bound<'_, PyAny>>,
        state: Option<&Bound<'_, PyAny>>,
        covariance: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let n = read_f64("transition", transition, "(N, N)")?.shape[0];
        let m = read_f64("measurement", measurement, "(M, N)")?.shape[0];
        let k = match control {
            Some(control) => read_f64("control", control, "(N, K)")?.shape[1],
            None => 0,
        };
        require("transition", n, n > 0, "at least one row")?;
        require("measurement", m, m > 0, "at least one row")?;
        let mut filter = DynamicKalmanFilter::new(n, m, k);
        filter.trans_matrix = sized("transition", transition, n, n)?;
        filter.meas_matrix = sized("measurement", measurement, m, n)?;
        filter.process_noise_cov = sized("process_noise", process_noise, n, n)?;
        filter.meas_noise_cov = sized("measurement_noise", measurement_noise, m, m)?;
        if let Some(control) = control {
            filter.control_matrix = sized("control", control, n, k)?;
        }
        if let Some(state) = state {
            filter.state_post = sized_vector("state", state, n)?;
        }
        if let Some(covariance) = covariance {
            filter.error_cov_post = sized("covariance", covariance, n, n)?;
        }
        filter.state_pre.clone_from(&filter.state_post);
        filter.error_cov_pre.clone_from(&filter.error_cov_post);
        Ok(Self {
            inner: Mutex::new(filter),
        })
    }

    /// Go one step ahead in time.
    ///
    /// Args:
    ///     control: (K,) input of this step.
    ///
    /// Returns:
    ///     The expected state, (N,) float64. Without a measurement it is also the new state.
    #[pyo3(signature = (control=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        control: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let inputs = self.with(py, |f| f.control_matrix.ncols())?;
        if control.is_some() && inputs == 0 {
            return Err(value_error("control", "the filter has no control matrix"));
        }
        let control = control
            .map(|c| sized_vector("control", c, inputs))
            .transpose()?;
        let state = self.with(py, |f| f.predict(control.as_ref()).as_slice().to_vec())?;
        Ok(array1(py, state))
    }

    /// Correct the state by a measurement, after `predict`.
    ///
    /// Args:
    ///     measurement: (M,).
    ///
    /// Returns:
    ///     The new state, (N,) float64.
    fn correct<'py>(
        &self,
        py: Python<'py>,
        measurement: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let size = self.with(py, |f| f.meas_matrix.nrows())?;
        let measurement = sized_vector("measurement", measurement, size)?;
        let state = self.with(py, |f| f.correct(&measurement).as_slice().to_vec())?;
        Ok(array1(py, state))
    }

    /// The state, (N,) float64.
    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(array1(
            py,
            self.with(py, |f| f.state_post.as_slice().to_vec())?,
        ))
    }

    /// The (N, N) covariance of the state.
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        dynamic_to_py(py, &self.with(py, |f| f.error_cov_post.clone())?)
    }

    /// The (N, M) gain of the last correction.
    #[getter]
    fn gain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        dynamic_to_py(py, &self.with(py, |f| f.gain.clone())?)
    }
}

impl KalmanFilter {
    fn with<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut DynamicKalmanFilter) -> T + Send,
    ) -> PyResult<T> {
        run_locked(py, "KalmanFilter", &self.inner, |filter| Ok(f(filter)))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BackgroundSubtractor>()?;
    m.add_class::<ObjectTracker>()?;
    m.add_class::<KalmanFilter>()?;
    crate::functions!(m, track_points, dense_flow, align_images);
    Ok(())
}
