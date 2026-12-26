//! Affine and similarity transforms between two lists of points.

use nalgebra::{Matrix4, SMatrix};

use super::*;

/// A (4, 4) matrix that applies `[A | t]`.
fn homogeneous(m: &SMatrix<f64, 3, 4>) -> Matrix4<f64> {
    m.insert_row(3, 0.0) + Matrix4::from_fn(|r, c| f64::from(u8::from(r == 3 && c == 3)))
}

/// Find the affine transform between points of two images, of which some are wrong,
/// `cv2.estimateAffine2D`.
///
/// Args:
///     source, target: (N, 2) float32 or float64 matching points, at least 3 that are not on a
///         line.
///     threshold: largest distance in the target between a right point and its match.
///     confidence, max_iterations, scoring: see `find_homography`.
///
/// Returns:
///     (affine, inliers): (2, 3) float64 [A | t] for `imgproc.warp_affine`; and which points
///     agree with it, (N,) bool. The same input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> source = np.array([[0.0, 0], [9, 0], [9, 9], [0, 9], [4, 5], [2, 7]])
///     >>> target = source @ [[2.0, 0], [1, 1]] + [3, 4]
///     >>> target[4] = 100
///     >>> affine, inliers = calib.estimate_affine_2d(source, target)
///     >>> affine.round(6) + 0.0
///     array([[2., 1., 3.],
///            [0., 1., 4.]])
///     >>> inliers
///     array([ True,  True,  True,  True, False,  True])
#[pyfunction]
#[pyo3(signature = (
    source, target, threshold=3.0, confidence=0.999, max_iterations=5000, scoring="msac"
))]
pub(super) fn estimate_affine_2d<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (source, target) = read_pairs(("source", source), ("target", target), 3)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "estimate_affine_2d", || {
        Ok::<_, Error>(cv_calib3d::estimate_affine_2d(&source, &target, &options)?)
    })?;
    Ok((matrix_to_py(py, &fit.model)?, array1(py, fit.mask)))
}

/// Find the rotation, scale and shift between points of two images, of which some are wrong,
/// `cv2.estimateAffinePartial2D`.
///
/// Args:
///     source, target: (N, 2) float32 or float64 matching points, at least 2.
///     threshold: largest distance in the target between a right point and its match.
///     confidence, max_iterations, scoring: see `find_homography`.
///
/// Returns:
///     (similarity, inliers): (2, 3) float64 [[a, -b, x], [b, a, y]], whose scale is
///     hypot(a, b) and whose angle is atan2(b, a); and which points agree with it, (N,) bool.
///     The same input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> source = np.array([[0.0, 0], [10, 0], [0, 10], [10, 10], [5, 5]])
///     >>> target = source @ [[0.0, 2], [-2, 0]] + [3, 4]  # twice as large, a quarter turn
///     >>> target[4] = 80
///     >>> similarity, inliers = calib.estimate_similarity_2d(source, target)
///     >>> similarity.round(6) + 0.0
///     array([[ 0., -2.,  3.],
///            [ 2.,  0.,  4.]])
///     >>> inliers
///     array([ True,  True,  True,  True, False])
#[pyfunction]
#[pyo3(signature = (
    source, target, threshold=3.0, confidence=0.999, max_iterations=5000, scoring="msac"
))]
pub(super) fn estimate_similarity_2d<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (source, target) = read_pairs(("source", source), ("target", target), 2)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "estimate_similarity_2d", || {
        let fit = cv_calib3d::estimate_affine_partial_2d(&source, &target, &options)?;
        Ok::<_, Error>(fit)
    })?;
    Ok((matrix_to_py(py, &fit.model)?, array1(py, fit.mask)))
}

/// Find the affine transform between points in space, of which some are wrong,
/// `cv2.estimateAffine3D`.
///
/// Args:
///     source, target: (N, 3) float32 or float64 matching points, at least 4 that are not in a
///         plane.
///     threshold: largest distance in the target between a right point and its match, in the
///         unit of the points.
///     confidence, max_iterations, scoring: see `find_homography`.
///
/// Returns:
///     (affine, inliers): (4, 4) float64, whose first three rows are the result of OpenCV; and
///     which points agree with it, (N,) bool. The same input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> source = np.random.default_rng(0).uniform(-1, 1, (20, 3))
///     >>> target = source * [1, 2, 3] + [4, 5, 6]
///     >>> target[7] += 1
///     >>> affine, inliers = calib.estimate_affine_3d(source, target, threshold=0.1)
///     >>> affine.round(6) + 0.0
///     array([[1., 0., 0., 4.],
///            [0., 2., 0., 5.],
///            [0., 0., 3., 6.],
///            [0., 0., 0., 1.]])
///     >>> np.flatnonzero(~inliers)
///     array([7])
#[pyfunction]
#[pyo3(signature = (
    source, target, threshold, confidence=0.999, max_iterations=5000, scoring="msac"
))]
pub(super) fn estimate_affine_3d<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (source, target) = read_matches::<3>(("source", source), ("target", target), 4)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "estimate_affine_3d", || {
        Ok::<_, Error>(cv_calib3d::estimate_affine_3d(&source, &target, &options)?)
    })?;
    Ok((
        matrix_to_py(py, &homogeneous(&fit.model))?,
        array1(py, fit.mask),
    ))
}

/// Find the rotation, shift and scale between points in space, of which some are wrong.
///
/// Aligns two reconstructions, or a reconstruction to surveyed points. OpenCV has no such
/// function; `cv2.estimateAffine3D` without a threshold is `fit_similarity_3d`.
///
/// Args:
///     source, target: (N, 3) float32 or float64 matching points, at least 3 that are not on a
///         line.
///     threshold: largest distance in the target between a right point and its match, in the
///         unit of the points.
///     with_scale: also find the scale; without it the result is a pose.
///     confidence, max_iterations, scoring: see `find_homography`.
///
/// Returns:
///     (similarity, inliers): (4, 4) float64 [[s R, t], [0, 1]], whose scale is the length of
///     each of the first three columns; and which points agree with it, (N,) bool. The same
///     input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> source = np.random.default_rng(0).uniform(-1, 1, (20, 3))
///     >>> target = 2 * source + [4, 5, 6]
///     >>> target[7] += 1
///     >>> similarity, inliers = calib.estimate_similarity_3d(source, target, threshold=0.1)
///     >>> similarity.round(6) + 0.0
///     array([[2., 0., 0., 4.],
///            [0., 2., 0., 5.],
///            [0., 0., 2., 6.],
///            [0., 0., 0., 1.]])
///     >>> np.flatnonzero(~inliers)
///     array([7])
#[pyfunction]
#[pyo3(signature = (
    source, target, threshold, with_scale=true, confidence=0.999, max_iterations=5000,
    scoring="msac"
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_similarity_3d<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    threshold: f64,
    with_scale: bool,
    confidence: f64,
    max_iterations: usize,
    scoring: &str,
) -> PyResult<(Matrix<'py>, Mask<'py>)> {
    let (source, target) = read_matches::<3>(("source", source), ("target", target), 3)?;
    let options = robust(threshold, confidence, max_iterations, scoring)?;
    let fit = run(py, "estimate_similarity_3d", || {
        let fit = cv_calib3d::estimate_similarity_3d(&source, &target, with_scale, &options)?;
        Ok::<_, Error>(fit)
    })?;
    Ok((
        matrix_to_py(py, &fit.model.to_homogeneous())?,
        array1(py, fit.mask),
    ))
}

/// Find the rotation, shift and scale that fit all points best, `cv2.estimateAffine3D` without
/// a threshold.
///
/// Args:
///     source, target: (N, 3) float32 or float64 matching points, at least 3 that are not on a
///         line. All must be right; see `estimate_similarity_3d` otherwise.
///     with_scale: also find the scale; without it the result is a pose.
///
/// Returns:
///     (4, 4) float64 [[s R, t], [0, 1]], with the least sum of squared distances in the target
///     (Umeyama's method).
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> source = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
///     >>> calib.fit_similarity_3d(source, 2 * source + [4, 5, 6]).round(6) + 0.0
///     array([[2., 0., 0., 4.],
///            [0., 2., 0., 5.],
///            [0., 0., 2., 6.],
///            [0., 0., 0., 1.]])
#[pyfunction]
#[pyo3(signature = (source, target, with_scale=true))]
pub(super) fn fit_similarity_3d<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    with_scale: bool,
) -> PyResult<Matrix<'py>> {
    let (source, target) = read_matches::<3>(("source", source), ("target", target), 3)?;
    let fit = run(py, "fit_similarity_3d", || {
        let fit = cv_calib3d::fit_similarity_3d(&source, &target, with_scale)?;
        Ok::<_, Error>(fit)
    })?;
    matrix_to_py(py, &fit.to_homogeneous())
}
