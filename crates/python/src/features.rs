//! `cv_native.features`: keypoints, descriptors and matching (cv-features).

use cv_core::tensor::{CpuTensor, TensorShape};
use cv_core::{Descriptor, Descriptors, KeyPoint, KeyPoints, Matches};
use cv_features::descriptor::DescriptorExtractor;
use cv_features::{BriefDescriptor, MatchType, Matcher};
use cv_imgproc::hough::LineSegment;
use image::GrayImage;
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use rayon::prelude::*;

use crate::errors::Result;
use crate::helpers::{
    Gray, array1, array2, choice, index_array, points2, positive, read, require, rows, run,
    same_length, value_error,
};
use crate::runtime::{compute_device, group};

type Array1<'py, T> = Bound<'py, PyArray1<T>>;
type Array2<'py, T> = Bound<'py, PyArray2<T>>;

/// What detectors that also describe return.
type Features<'py> = (PyKeyPoints, Array2<'py, u8>);

// ── Keypoints ────────────────────────────────────────────────────────────────

/// One keypoint, as `KeyPoints[i]` returns it.
///
/// Attributes:
///     x, y: position in pixels.
///     size: diameter of the neighbourhood in pixels.
///     angle: orientation in degrees, -1 when it has none.
///     response: strength of the detector at this point.
///     octave: pyramid level it was found on.
///     class_id: free for the user, -1 by default.
#[pyclass(module = "cv_native.features", name = "KeyPoint", frozen, get_all, eq)]
#[derive(PartialEq)]
pub struct PyKeyPoint {
    x: f64,
    y: f64,
    size: f64,
    angle: f64,
    response: f64,
    octave: i32,
    class_id: i32,
}

#[pymethods]
impl PyKeyPoint {
    fn __repr__(&self) -> String {
        format!(
            "KeyPoint(x={}, y={}, size={}, angle={}, response={}, octave={}, class_id={})",
            self.x, self.y, self.size, self.angle, self.response, self.octave, self.class_id
        )
    }
}

impl From<&KeyPoint> for PyKeyPoint {
    fn from(k: &KeyPoint) -> Self {
        Self {
            x: k.x,
            y: k.y,
            size: k.size,
            angle: k.angle,
            response: k.response,
            octave: k.octave,
            class_id: k.class_id,
        }
    }
}

/// A list of keypoints, stored so that each attribute is one array.
///
/// Args:
///     xy: (N, 2) float64 positions in pixels.
///     size, angle, response: (N,) float64; 1, -1 (none) and 0 when omitted.
///     octave, class_id: (N,) int32; 0 and -1 when omitted.
///
/// An index gives a `KeyPoint`; a slice, an index array or a mask gives `KeyPoints`. The
/// attributes are copies.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> points = features.KeyPoints(np.array([[1.0, 2], [3, 4], [5, 6]]))
///     >>> points[points.xy[:, 0] > 2].xy
///     array([[3., 4.],
///            [5., 6.]])
///     >>> points[-1].y
///     6.0
#[pyclass(module = "cv_native.features", name = "KeyPoints", frozen)]
#[derive(Clone)]
pub struct PyKeyPoints(pub KeyPoints);

impl PyKeyPoints {
    fn column<'py, T: Element>(
        &self,
        py: Python<'py>,
        f: impl Fn(&KeyPoint) -> T,
    ) -> Array1<'py, T> {
        array1(py, self.0.keypoints.iter().map(f).collect())
    }
}

/// Copy an optional per-keypoint column into the keypoints.
fn set_column<T: Element + Copy>(
    keypoints: &mut [KeyPoint],
    name: &str,
    column: Option<&Bound<'_, PyAny>>,
    set: impl Fn(&mut KeyPoint, T),
) -> PyResult<()> {
    let Some(column) = column else {
        return Ok(());
    };
    let values = read::<T>(name, column, "(N,)")?.data;
    same_length(name, values.len(), keypoints.len())?;
    for (keypoint, value) in keypoints.iter_mut().zip(values) {
        set(keypoint, value);
    }
    Ok(())
}

#[pymethods]
impl PyKeyPoints {
    #[new]
    #[pyo3(signature = (xy, size=None, angle=None, response=None, octave=None, class_id=None))]
    fn new(
        xy: &Bound<'_, PyAny>,
        size: Option<&Bound<'_, PyAny>>,
        angle: Option<&Bound<'_, PyAny>>,
        response: Option<&Bound<'_, PyAny>>,
        octave: Option<&Bound<'_, PyAny>>,
        class_id: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut points: Vec<KeyPoint> = points2("xy", xy)?
            .into_iter()
            .map(|[x, y]| KeyPoint::new(x, y))
            .collect();
        set_column(&mut points, "size", size, |k, v| k.size = v)?;
        set_column(&mut points, "angle", angle, |k, v| k.angle = v)?;
        set_column(&mut points, "response", response, |k, v| k.response = v)?;
        set_column(&mut points, "octave", octave, |k, v| k.octave = v)?;
        set_column(&mut points, "class_id", class_id, |k, v| k.class_id = v)?;
        Ok(Self(KeyPoints { keypoints: points }))
    }

    /// The positions, (N, 2) float64.
    #[getter]
    fn xy<'py>(&self, py: Python<'py>) -> PyResult<Array2<'py, f64>> {
        rows(py, self.0.keypoints.iter().map(|k| [k.x, k.y]))
    }

    /// The diameters in pixels, (N,) float64.
    #[getter]
    fn size<'py>(&self, py: Python<'py>) -> Array1<'py, f64> {
        self.column(py, |k| k.size)
    }

    /// The orientations in degrees, (N,) float64, -1 where there is none.
    #[getter]
    fn angle<'py>(&self, py: Python<'py>) -> Array1<'py, f64> {
        self.column(py, |k| k.angle)
    }

    /// The strengths, (N,) float64.
    #[getter]
    fn response<'py>(&self, py: Python<'py>) -> Array1<'py, f64> {
        self.column(py, |k| k.response)
    }

    /// The pyramid levels, (N,) int32.
    #[getter]
    fn octave<'py>(&self, py: Python<'py>) -> Array1<'py, i32> {
        self.column(py, |k| k.octave)
    }

    /// The class numbers, (N,) int32.
    #[getter]
    fn class_id<'py>(&self, py: Python<'py>) -> Array1<'py, i32> {
        self.column(py, |k| k.class_id)
    }

    fn __len__(&self) -> usize {
        self.0.keypoints.len()
    }

    /// NumPy interprets every index that is not a plain integer, so all forms of
    /// array indexing work.
    fn __getitem__<'py>(&self, index: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = index.py();
        let points = &self.0.keypoints;
        // Loops ask for one keypoint at a time. For NumPy a bool is a mask.
        if !index.is_instance_of::<PyBool>()
            && let Ok(i) = index.extract::<isize>()
        {
            let from_start = if i < 0 {
                i.checked_add_unsigned(points.len())
            } else {
                Some(i)
            };
            let point = from_start
                .and_then(|i| points.get(usize::try_from(i).ok()?))
                .ok_or_else(|| {
                    let count = points.len();
                    PyIndexError::new_err(format!(
                        "index {i} is out of bounds for {count} keypoints"
                    ))
                })?;
            return Ok(Bound::new(py, PyKeyPoint::from(point))?.into_any());
        }
        let picked = index_array(py, 0..points.len()).as_any().get_item(index)?;
        let picked = picked.cast_into::<PyArray1<i64>>().map_err(|_| {
            PyIndexError::new_err("expected an index that gives a one-dimensional selection")
        })?;
        let keypoints = picked
            .readonly()
            .as_array()
            .iter()
            .map(|&i| points[i as usize])
            .collect();
        Ok(Bound::new(py, Self(KeyPoints { keypoints }))?.into_any())
    }

    fn __repr__(&self) -> String {
        format!("KeyPoints({} keypoints)", self.0.keypoints.len())
    }
}

// ── Detectors ────────────────────────────────────────────────────────────────

/// Run a detector that takes a gray image.
fn detect(
    py: Python<'_>,
    what: &str,
    image: &Bound<'_, PyAny>,
    f: impl FnOnce(&GrayImage) -> KeyPoints + Send,
) -> PyResult<PyKeyPoints> {
    let image = Gray::read("image", image)?.image;
    run(py, what, || Ok(PyKeyPoints(f(&image))))
}

/// Find corners with FAST-9-16, `cv2.FastFeatureDetector`.
///
/// Args:
///     image: (H, W) uint8.
///     threshold: how much brighter or darker than the centre 9 pixels on the circle must be.
///     nonmax_suppression: keep only the strongest of neighbouring corners.
///
/// Returns:
///     KeyPoints from top to bottom; `response` is the score.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.zeros((20, 20), np.uint8)
///     >>> image[10, 8] = 255
///     >>> features.fast_detect(image).xy
///     array([[ 8., 10.]])
#[pyfunction]
#[pyo3(signature = (image, threshold=20, nonmax_suppression=true))]
fn fast_detect(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    threshold: u8,
    nonmax_suppression: bool,
) -> PyResult<PyKeyPoints> {
    detect(py, "fast_detect", image, |image| {
        cv_features::fast_detect_opencv(image, threshold, nonmax_suppression)
    })
}

/// Check the window sizes that the corner detectors share.
fn corner_window(block_size: i32, ksize: i32) -> PyResult<()> {
    require(
        "block_size",
        block_size,
        block_size >= 3 && block_size % 2 == 1 && block_size < 1000,
        "an odd number of at least 3",
    )?;
    require("ksize", ksize, matches!(ksize, 3 | 5 | 7), "3, 5 or 7")?;
    Ok(())
}

/// Find corners where the Harris response is a local maximum.
///
/// Args:
///     image: (H, W) uint8.
///     threshold: smallest response, det(M) - k trace(M)^2 of the gradient matrix M. It
///         depends on ksize and on the contrast; start with the strongest `response`.
///     block_size: side of the Gaussian window for M, odd.
///     ksize: size of the Sobel kernel, 3, 5 or 7.
///     k: Harris parameter, 0.04 to 0.06.
///
/// Returns:
///     KeyPoints; `response` is the Harris response.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.zeros((20, 20), np.uint8)
///     >>> image[8:, 8:] = 255
///     >>> bool(np.abs(features.harris_detect(image, 1e6).xy - 8).max() <= 1)
///     True
#[pyfunction]
#[pyo3(signature = (image, threshold, block_size=3, ksize=3, k=0.04))]
fn harris_detect(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    threshold: f64,
    block_size: i32,
    ksize: i32,
    k: f64,
) -> PyResult<PyKeyPoints> {
    corner_window(block_size, ksize)?;
    require("k", k, k.is_finite(), "a finite number")?;
    require("threshold", threshold, !threshold.is_nan(), "a number")?;
    detect(py, "harris_detect", image, |image| {
        cv_features::harris_detect(image, block_size, ksize, k, threshold)
    })
}

/// Find the corners that are best to track (Shi-Tomasi), `cv2.goodFeaturesToTrack`.
///
/// Args:
///     image: (H, W) uint8.
///     max_corners: the most corners to return, strongest first.
///     quality_level: smallest strength, as a fraction of the strongest corner.
///     min_distance: smallest distance between corners in pixels.
///     block_size: side of the Gaussian window for the gradient matrix, odd.
///     ksize: size of the Sobel kernel, 3, 5 or 7.
///
/// Returns:
///     KeyPoints, strongest first; `response` is the smaller eigenvalue.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.zeros((40, 40), np.uint8)
///     >>> image[10:30, 10:30] = 255
///     >>> len(features.gftt_detect(image, max_corners=10, quality_level=0.5))
///     4
#[pyfunction]
#[pyo3(signature = (
    image, max_corners=1000, quality_level=0.01, min_distance=5.0, block_size=3, ksize=3
))]
fn gftt_detect(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    max_corners: usize,
    quality_level: f64,
    min_distance: f64,
    block_size: i32,
    ksize: i32,
) -> PyResult<PyKeyPoints> {
    corner_window(block_size, ksize)?;
    require(
        "quality_level",
        quality_level,
        quality_level > 0.0 && quality_level <= 1.0,
        "a number above 0 and up to 1",
    )?;
    require(
        "min_distance",
        min_distance,
        min_distance >= 0.0,
        "a number that is not negative",
    )?;
    detect(py, "gftt_detect", image, |image| {
        cv_features::gftt_detect_with_params(
            image,
            max_corners,
            quality_level,
            min_distance,
            block_size,
            ksize,
        )
    })
}

fn image_tensor(image: GrayImage) -> Result<CpuTensor<u8>> {
    let shape = TensorShape::new(1, image.height() as usize, image.width() as usize);
    Ok(CpuTensor::from_vec(image.into_raw(), shape)?)
}

/// Descriptors as an `(N, bytes)` array, also when there are none.
fn descriptors_to_py(
    py: Python<'_>,
    descriptors: Descriptors,
    bytes: usize,
) -> PyResult<Array2<'_, u8>> {
    let mut data = Vec::with_capacity(descriptors.len() * bytes);
    for d in descriptors.iter() {
        data.extend_from_slice(&d.data);
    }
    array2(py, data, bytes)
}

/// Run a detector that also describes; row i of the array belongs to keypoint i.
fn detect_and_compute<'py>(
    py: Python<'py>,
    what: &str,
    image: &Bound<'py, PyAny>,
    bytes: usize,
    f: impl FnOnce(&CpuTensor<u8>) -> Result<(KeyPoints, Descriptors)> + Send,
) -> PyResult<Features<'py>> {
    let image = Gray::read("image", image)?.image;
    let (keypoints, descriptors) = run(py, what, || f(&image_tensor(image)?))?;
    Ok((
        PyKeyPoints(keypoints),
        descriptors_to_py(py, descriptors, bytes)?,
    ))
}

/// Find and describe keypoints with ORB, `cv2.ORB_create(...).detectAndCompute`.
///
/// Args:
///     image: (H, W) uint8.
///     n_features: the most keypoints to keep.
///     scale_factor: size ratio between pyramid levels, 1.2 to 2.
///     n_levels: number of pyramid levels.
///     fast_threshold: threshold of the FAST detector; lower finds more.
///     even_spread: spread the keypoints over the image and the pyramid instead of keeping the
///         strongest as OpenCV does, which crowd together. Good for tracking and for camera
///         poses. The value is the FAST threshold for parts of the image without a corner at
///         `fast_threshold`; 7 is a good choice.
///
/// Returns:
///     (keypoints, descriptors): KeyPoints and (N, 32) uint8 to match with the "hamming"
///     norm.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.random.default_rng(0).integers(0, 256, (120, 160), np.uint8)
///     >>> keypoints, descriptors = features.orb_detect_and_compute(image, n_features=50)
///     >>> descriptors.shape == (len(keypoints), 32)
///     True
#[pyfunction]
#[pyo3(signature = (image, n_features=500, scale_factor=1.2, n_levels=8, fast_threshold=20, even_spread=None))]
fn orb_detect_and_compute<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    n_features: usize,
    scale_factor: f32,
    n_levels: usize,
    fast_threshold: u8,
    even_spread: Option<u8>,
) -> PyResult<Features<'py>> {
    let scales = cv_features::orb::MIN_SCALE_FACTOR..=cv_features::orb::MAX_SCALE_FACTOR;
    require(
        "scale_factor",
        scale_factor,
        scales.contains(&scale_factor),
        "1.2 to 2",
    )?;
    require(
        "n_levels",
        n_levels,
        (1..=32).contains(&n_levels),
        "1 to 32",
    )?;
    let mut orb = cv_features::Orb::new()
        .with_n_features_opt_in(n_features)
        .with_scale_factor(scale_factor)
        .with_n_levels(n_levels)
        .with_fast_threshold(fast_threshold);
    if let Some(low_threshold) = even_spread {
        orb = orb.with_even_spread(low_threshold);
    }
    detect_and_compute(py, "orb_detect_and_compute", image, 32, |image| {
        let (device, group) = (compute_device()?, group()?);
        Ok(cv_features::orb::detect_and_compute_ctx(
            &orb, &device, &group, image,
        ))
    })
}

/// Find and describe keypoints with SIFT, `cv2.SIFT_create(...).detectAndCompute`.
///
/// The result is that of OpenCV with `enable_precise_upscale=True`, up to rounding, when
/// `n_octaves` is large enough: OpenCV derives it from the image size.
///
/// Args:
///     image: (H, W) uint8.
///     n_features: keep only this many keypoints, the strongest first; 0 keeps all.
///     n_layers: number of scales per octave.
///     contrast_threshold: drop points weaker than this; higher finds fewer.
///     edge_threshold: drop points on edges longer than this ratio; higher finds more.
///     sigma: blur of the first scale in pixels.
///     n_octaves: number of image sizes to search, each half of the one before.
///     upsample: also search the image at twice its size, for the finest detail.
///     root: return RootSIFT descriptors, which tell right from wrong matches better. Both
///         images of a pair need the same setting. OpenCV has only the plain ones.
///
/// Returns:
///     (keypoints, descriptors): KeyPoints and (N, 128) uint8 to match with the "l2" norm.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.zeros((64, 64), np.uint8)
///     >>> image[20:30, 20:30], image[40:52, 38:50] = 255, 128
///     >>> keypoints, descriptors = features.sift_detect_and_compute(image)
///     >>> descriptors.shape == (len(keypoints), 128)
///     True
#[pyfunction]
#[pyo3(signature = (
    image, n_features=0, n_layers=3, contrast_threshold=0.04, edge_threshold=10.0, sigma=1.6,
    n_octaves=4, upsample=true, root=false
))]
// One argument per argument of the Python function.
#[expect(clippy::too_many_arguments)]
fn sift_detect_and_compute<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    n_features: usize,
    n_layers: usize,
    contrast_threshold: f32,
    edge_threshold: f32,
    sigma: f32,
    n_octaves: usize,
    upsample: bool,
    root: bool,
) -> PyResult<Features<'py>> {
    let sift = cv_features::Sift {
        n_octaves: require(
            "n_octaves",
            n_octaves,
            (1..=16).contains(&n_octaves),
            "1 to 16",
        )?,
        n_layers: require(
            "n_layers",
            n_layers,
            (1..=16).contains(&n_layers),
            "1 to 16",
        )?,
        // The filters grow with sigma until they do not fit into memory.
        sigma: require(
            "sigma",
            positive("sigma", sigma)?,
            sigma <= 1e4,
            "at most 10000",
        )?,
        contrast_threshold: positive("contrast_threshold", contrast_threshold)?,
        edge_threshold: positive("edge_threshold", edge_threshold)?,
        upsample,
        n_features,
    };
    detect_and_compute(py, "sift_detect_and_compute", image, 128, |image| {
        let (mut keypoints, mut descriptors) =
            sift.detect_and_compute(&compute_device()?, image)?;
        if root {
            cv_features::sift::to_root_sift(&mut descriptors);
        }
        // cv-features reports the sigma of the scale; `KeyPoint.size` is a diameter.
        for k in &mut keypoints.keypoints {
            k.size *= 2.0;
        }
        Ok((keypoints, descriptors))
    })
}

const DIFFUSIVITIES: &[(&str, cv_features::DiffusivityType)] = &[
    ("pm_g1", cv_features::DiffusivityType::PeronaMalik1),
    ("pm_g2", cv_features::DiffusivityType::PeronaMalik2),
    ("weickert", cv_features::DiffusivityType::Weickert),
    ("charbonnier", cv_features::DiffusivityType::Charbonnier),
];

/// Find and describe keypoints with AKAZE.
///
/// The descriptors are RETINA's own 64 byte variant: they do not match those of
/// `cv2.AKAZE_create`, and they do not turn with the image, so use ORB or SIFT when the
/// camera may roll.
///
/// Args:
///     image: (H, W) uint8.
///     threshold: smallest response of the detector; lower finds more.
///     n_octaves: number of times the image is halved.
///     n_sublevels: number of scales per octave.
///     diffusivity: "pm_g1", "pm_g2", "weickert" or "charbonnier".
///
/// Returns:
///     (keypoints, descriptors): KeyPoints and (N, 64) uint8 to match with the "hamming"
///     norm.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.zeros((64, 64), np.uint8)
///     >>> image[20:30, 20:30], image[40:52, 38:50] = 255, 128
///     >>> keypoints, descriptors = features.akaze_detect_and_compute(image)
///     >>> descriptors.shape == (len(keypoints), 64)
///     True
#[pyfunction]
#[pyo3(signature = (image, threshold=0.001, n_octaves=4, n_sublevels=4, diffusivity="pm_g2"))]
fn akaze_detect_and_compute<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    threshold: f32,
    n_octaves: usize,
    n_sublevels: usize,
    diffusivity: &str,
) -> PyResult<Features<'py>> {
    let akaze = cv_features::Akaze::new(cv_features::AkazeParams {
        n_octaves: require(
            "n_octaves",
            n_octaves,
            (1..=16).contains(&n_octaves),
            "1 to 16",
        )?,
        n_sublevels: require(
            "n_sublevels",
            n_sublevels,
            (1..=16).contains(&n_sublevels),
            "1 to 16",
        )?,
        threshold: positive("threshold", threshold)?,
        diffusivity: choice("diffusivity", diffusivity, DIFFUSIVITIES)?,
    });
    detect_and_compute(py, "akaze_detect_and_compute", image, 64, |image| {
        Ok(akaze.detect_and_compute_ctx(&compute_device()?, image)?)
    })
}

/// Describe keypoints with BRIEF, turned to their orientation when they have one.
///
/// Args:
///     image: (H, W) uint8. Smooth it first: BRIEF compares single pixels.
///     keypoints: KeyPoints.
///     n_bytes: length of a descriptor: 16, 32 or 64.
///
/// Returns:
///     (keypoints, descriptors): the KeyPoints that are at least 15 pixels from the border,
///     and (N, n_bytes) uint8 to match with the "hamming" norm.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.random.default_rng(0).integers(0, 256, (60, 60), np.uint8)
///     >>> points = features.KeyPoints(np.array([[30.0, 30], [2, 2]]))
///     >>> kept, descriptors = features.brief_compute(image, points)
///     >>> kept.xy, descriptors.shape
///     (array([[30., 30.]]), (1, 32))
#[pyfunction]
#[pyo3(signature = (image, keypoints, n_bytes=32))]
fn brief_compute<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    keypoints: &PyKeyPoints,
    n_bytes: usize,
) -> PyResult<Features<'py>> {
    let image = Gray::read("image", image)?.image;
    require(
        "n_bytes",
        n_bytes,
        matches!(n_bytes, 16 | 32 | 64),
        "16, 32 or 64",
    )?;
    let (kept, descriptors) = run(py, "brief_compute", || {
        // The extractor drops keypoints near the border without saying which, so
        // describe them one by one.
        let brief = BriefDescriptor::new(n_bytes, 31);
        let described: Vec<(KeyPoint, Descriptor)> = keypoints
            .0
            .keypoints
            .par_iter()
            .filter_map(|&keypoint| {
                let one = KeyPoints {
                    keypoints: vec![keypoint],
                };
                let descriptor = brief.extract(&image, &one).descriptors.pop()?;
                Some((keypoint, descriptor))
            })
            .collect();
        let (keypoints, descriptors) = described.into_iter().unzip();
        Ok((KeyPoints { keypoints }, Descriptors { descriptors }))
    })?;
    Ok((
        PyKeyPoints(kept),
        descriptors_to_py(py, descriptors, n_bytes)?,
    ))
}

/// Describe line segments with a binary pattern of the gradients around them.
///
/// Args:
///     image: (H, W) uint8.
///     segments: (N, 4) float32 of (x1, y1, x2, y2), for example from
///         `imgproc.hough_lines_p`.
///     bandwidth: width of the band around the line in samples, 1 to 8.
///
/// Returns:
///     (N, 32) uint8 to match with the "hamming" norm.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> image = np.random.default_rng(0).integers(0, 256, (60, 60), np.uint8)
///     >>> segments = np.array([[10, 10, 50, 40]], np.float32)
///     >>> features.lbd_compute(image, segments).shape
///     (1, 32)
#[pyfunction]
#[pyo3(signature = (image, segments, bandwidth=7))]
fn lbd_compute<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    segments: &Bound<'py, PyAny>,
    bandwidth: usize,
) -> PyResult<Array2<'py, u8>> {
    let image = Gray::read("image", image)?.image;
    let segments = read::<f32>("segments", segments, "(N, 4)")?;
    require(
        "bandwidth",
        bandwidth,
        (1..=8).contains(&bandwidth),
        "1 to 8",
    )?;
    let data = run(py, "lbd_compute", || {
        let (segments, _) = segments.data.as_chunks::<4>();
        let segments: Vec<LineSegment> = segments
            .iter()
            .map(|&[x1, y1, x2, y2]| LineSegment { x1, y1, x2, y2 })
            .collect();
        let lbd = cv_features::Lbd::new(cv_features::LbdParams {
            n_bandwidth: bandwidth,
            ..Default::default()
        });
        Ok(lbd
            .compute(&image, &segments)
            .into_iter()
            .flat_map(|d| d.data)
            .collect())
    })?;
    array2(py, data, 32)
}

// ── Matching ─────────────────────────────────────────────────────────────────

/// Read two descriptor arrays of the same width.
fn read_descriptor_pair(
    query: &Bound<'_, PyAny>,
    train: &Bound<'_, PyAny>,
) -> PyResult<(Descriptors, Descriptors)> {
    let query = read::<u8>("query", query, "(N, B)")?;
    let bytes = query.shape[1];
    require("query", bytes, bytes > 0, "descriptors of at least 1 byte")?;
    let train = read::<u8>("train", train, &format!("(M, {bytes})"))?;
    let split = |data: Vec<u8>| Descriptors {
        descriptors: data
            .chunks_exact(bytes)
            .map(|d| Descriptor::new(d.to_vec(), KeyPoint::new(0.0, 0.0)))
            .collect(),
    };
    Ok((split(query.data), split(train.data)))
}

fn check_ratio(ratio: Option<f32>) -> PyResult<()> {
    if let Some(ratio) = ratio {
        require(
            "ratio",
            ratio,
            ratio > 0.0 && ratio <= 1.0,
            "a number above 0 and up to 1",
        )?;
    }
    Ok(())
}

type MatchArrays<'py> = (Array2<'py, i64>, Array1<'py, f32>);

fn matches_to_py(py: Python<'_>, matches: Matches) -> PyResult<MatchArrays<'_>> {
    let m = &matches.matches;
    Ok((
        rows(
            py,
            m.iter()
                .map(|m| [i64::from(m.query_idx), i64::from(m.train_idx)]),
        )?,
        array1(py, m.iter().map(|m| m.distance).collect()),
    ))
}

/// Find the closest train descriptor for every query descriptor, `cv2.BFMatcher`.
///
/// Args:
///     query: (N, B) uint8.
///     train: (M, B) uint8.
///     norm: "hamming" for binary descriptors (ORB, BRIEF, AKAZE), "l2" for SIFT.
///     ratio: keep a match only when its distance is at most this fraction of the second best
///         (Lowe's ratio test), for example 0.75.
///     cross_check: keep a match only when it is also the best one from train to query.
///
/// Returns:
///     (pairs, distances): (K, 2) int64 with the query and the train index of each match, in
///     query order, and (K,) float32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> train = np.random.default_rng(0).integers(0, 256, (20, 32), np.uint8)
///     >>> pairs, distances = features.match_descriptors(train[[3, 7]], train, ratio=0.8)
///     >>> pairs
///     array([[0, 3],
///            [1, 7]])
#[pyfunction]
#[pyo3(signature = (query, train, norm="hamming", ratio=None, cross_check=false))]
fn match_descriptors<'py>(
    py: Python<'py>,
    query: &Bound<'py, PyAny>,
    train: &Bound<'py, PyAny>,
    norm: &str,
    ratio: Option<f32>,
    cross_check: bool,
) -> PyResult<MatchArrays<'py>> {
    let l2 = choice("norm", norm, &[("hamming", false), ("l2", true)])?;
    check_ratio(ratio)?;
    let (query, train) = read_descriptor_pair(query, train)?;
    let matches = run(py, "match_descriptors", || {
        let mut matcher = Matcher::new(if l2 {
            MatchType::BruteForceL2
        } else {
            MatchType::BruteForceHamming
        });
        if let Some(ratio) = ratio {
            matcher = matcher.with_ratio_test(ratio);
        }
        if cross_check {
            matcher = matcher.with_cross_check();
        }
        Ok(matcher.match_descriptors(&query, &train))
    })?;
    matches_to_py(py, matches)
}

/// Find the k closest train descriptors for every query descriptor, by Hamming distance.
///
/// Args:
///     query: (N, B) uint8.
///     train: (M, B) uint8.
///     k: number of neighbours, at most M.
///
/// Returns:
///     (indices, distances): (N, k) int64 and (N, k) float32, closest first.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> train = np.array([[0b0000], [0b0001], [0b1111]], np.uint8)
///     >>> indices, distances = features.knn_match(train[:1], train, k=2)
///     >>> indices, distances
///     (array([[0, 1]]), array([[0., 1.]], dtype=float32))
#[pyfunction]
#[pyo3(signature = (query, train, k=2))]
fn knn_match<'py>(
    py: Python<'py>,
    query: &Bound<'py, PyAny>,
    train: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<(Array2<'py, i64>, Array2<'py, f32>)> {
    let (query, train) = read_descriptor_pair(query, train)?;
    let count = train.len();
    require(
        "k",
        k,
        (1..=count).contains(&k),
        &format!("1 to {count}, the number of train descriptors"),
    )?;
    let (indices, distances) = run(py, "knn_match", || {
        Ok(cv_features::knn_match(&query, &train, k)
            .iter()
            .flatten()
            .map(|m| (i64::from(m.train_idx), m.distance))
            .unzip())
    })?;
    Ok((array2(py, indices, k)?, array2(py, distances, k)?))
}

/// Find a close train descriptor for every query descriptor with random k-d trees.
///
/// Faster than `match_descriptors` for thousands of descriptors, but it often returns another
/// one than the closest: about half the time for ORB descriptors of two photos.
///
/// Args:
///     query: (N, B) uint8, binary descriptors.
///     train: (M, B) uint8.
///     ratio: see `match_descriptors`.
///
/// Returns:
///     (pairs, distances): (K, 2) int64 and (K,) float32 Hamming distances.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> train = np.random.default_rng(0).integers(0, 256, (20, 32), np.uint8)
///     >>> features.flann_match(train, train)[1].max()
///     np.float32(0.0)
#[pyfunction]
#[pyo3(signature = (query, train, ratio=None))]
fn flann_match<'py>(
    py: Python<'py>,
    query: &Bound<'py, PyAny>,
    train: &Bound<'py, PyAny>,
    ratio: Option<f32>,
) -> PyResult<MatchArrays<'py>> {
    check_ratio(ratio)?;
    let (query, train) = read_descriptor_pair(query, train)?;
    let matches = run(py, "flann_match", || {
        let mut matcher = cv_features::FlannMatcher::new();
        if let Some(ratio) = ratio {
            matcher = matcher.with_ratio_test(ratio);
        }
        matcher.train(&train);
        Ok(matcher.match_descriptors(&query))
    })?;
    matches_to_py(py, matches)
}

/// Pair rows with columns at the lowest total cost, `scipy.optimize.linear_sum_assignment`.
///
/// Args:
///     cost: (N, M) float64, finite.
///
/// Returns:
///     (min(N, M), 2) int64 pairs of row and column, in row order.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import features
///     >>> features.linear_assignment(np.array([[1.0, 5], [2, 9]]))
///     array([[0, 1],
///            [1, 0]])
#[pyfunction]
fn linear_assignment<'py>(py: Python<'py>, cost: &Bound<'py, PyAny>) -> PyResult<Array2<'py, i64>> {
    let cost = read::<f64>("cost", cost, "(N, M)")?;
    if cost.data.iter().any(|v| !v.is_finite()) {
        return Err(value_error("cost", "expected finite values"));
    }
    let columns = cost.shape[1];
    let mut pairs = run(py, "linear_assignment", || {
        let rows: Vec<Vec<f64>> = cost
            .data
            .chunks_exact(columns.max(1))
            .map(<[f64]>::to_vec)
            .collect();
        Ok(cv_features::hungarian_matching(&rows))
    })?;
    pairs.sort_unstable();
    rows(py, pairs.into_iter().map(|(r, c)| [r as i64, c as i64]))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyKeyPoint>()?;
    m.add_class::<PyKeyPoints>()?;
    crate::functions!(
        m,
        fast_detect,
        harris_detect,
        gftt_detect,
        orb_detect_and_compute,
        sift_detect_and_compute,
        akaze_detect_and_compute,
        brief_compute,
        lbd_compute,
        match_descriptors,
        knn_match,
        flann_match,
        linear_assignment,
    );
    Ok(())
}
