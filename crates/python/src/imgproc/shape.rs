//! Contours, connected components, distance transform and Hough transforms.

use cv_core::tensor::{CpuTensor, TensorShape};
use cv_imgproc::{Contour, ContourApproximation, ContourRetrieval, DistanceType, hough};
use nalgebra::Point2;
use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{Error, Result};
use crate::helpers::{
    Gray, array2, choice, points2, read, read_tensor, require, rows, run, value_error,
};
use crate::runtime::group;

type Points<'py> = Bound<'py, PyArray2<i32>>;

/// `((center_x, center_y), (width, height), angle)`, as OpenCV describes a rotated rectangle.
type RotatedRect = ((f64, f64), (f64, f64), f64);

fn read_contour(obj: &Bound<'_, PyAny>) -> PyResult<Contour> {
    let input = read::<i32>("contour", obj, "(N, 2)")?;
    let (points, _) = input.data.as_chunks::<2>();
    Ok(Contour {
        points: points.iter().map(|&[x, y]| (x, y)).collect(),
    })
}

fn contour_to_py(py: Python<'_>, contour: Contour) -> PyResult<Points<'_>> {
    rows(py, contour.points.into_iter().map(|(x, y)| [x, y]))
}

const RETRIEVALS: &[(&str, ContourRetrieval)] = &[
    ("external", ContourRetrieval::External),
    ("list", ContourRetrieval::List),
    ("ccomp", ContourRetrieval::CComp),
    ("tree", ContourRetrieval::Tree),
];

/// Trace the outlines of the white shapes in a binary image, `cv2.findContours`.
///
/// Args:
///     image: (H, W) uint8; pixels that are not 0 are white.
///     mode: "external" returns only the outermost outlines, "list" all without a hierarchy,
///         "ccomp" all in two levels (shapes and their holes), "tree" all, fully nested.
///     method: "simple" keeps only the corners, "none" every pixel.
///
/// Returns:
///     (contours, hierarchy): a list of (N, 2) int32 arrays of (x, y), and (C, 4) int32 with
///     the index of the next and previous contour on the same level, the first child and the
///     parent, -1 for none.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((6, 6), np.uint8)
///     >>> image[1:4, 2:5] = 255
///     >>> contours, hierarchy = imgproc.find_contours(image)
///     >>> contours[0].tolist()
///     [[2, 1], [2, 3], [4, 3], [4, 1]]
#[pyfunction]
#[pyo3(signature = (image, mode="external", method="simple"))]
fn find_contours<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    mode: &str,
    method: &str,
) -> PyResult<(Vec<Points<'py>>, Points<'py>)> {
    let image = read_tensor::<u8>("image", image, "(H, W) or (H, W, 1)")?;
    let mode = choice("mode", mode, RETRIEVALS)?;
    let method = choice(
        "method",
        method,
        &[
            ("simple", ContourApproximation::Simple),
            ("none", ContourApproximation::None),
        ],
    )?;
    let (contours, hierarchy) = run(py, "find_contours", || {
        Ok(cv_imgproc::find_contours_with(&image, mode, method)?)
    })?;
    let contours = contours
        .into_iter()
        .map(|c| rows(py, c.points.into_iter().map(|(x, y)| [x as i32, y as i32])))
        .collect::<PyResult<_>>()?;
    Ok((contours, rows(py, hierarchy)?))
}

/// Compute the area inside a contour, `cv2.contourArea`.
///
/// Args:
///     contour: (N, 2) int32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.contour_area(np.array([[0, 0], [4, 0], [4, 3]], np.int32))
///     6.0
#[pyfunction]
fn contour_area(py: Python<'_>, contour: &Bound<'_, PyAny>) -> PyResult<f64> {
    let contour = read_contour(contour)?;
    run(py, "contour_area", || {
        Ok(cv_imgproc::contour_area(&contour))
    })
}

/// Compute the length of a contour, `cv2.arcLength`.
///
/// Args:
///     contour: (N, 2) int32.
///     closed: whether to count the line from the last point back to the first.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> triangle = np.array([[0, 0], [4, 0], [4, 3]], np.int32)
///     >>> imgproc.arc_length(triangle), imgproc.arc_length(triangle, closed=False)
///     (12.0, 7.0)
#[pyfunction]
#[pyo3(signature = (contour, closed=true))]
fn arc_length(py: Python<'_>, contour: &Bound<'_, PyAny>, closed: bool) -> PyResult<f64> {
    let contour = read_contour(contour)?;
    run(py, "arc_length", || {
        Ok(cv_imgproc::contour_perimeter_ex(&contour, closed))
    })
}

/// Compute the upright box around a contour, `cv2.boundingRect`.
///
/// Args:
///     contour: (N, 2) int32, not empty.
///
/// Returns:
///     (x, y, width, height).
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.bounding_rect(np.array([[2, 1], [4, 6]], np.int32))
///     (2, 1, 3, 6)
#[pyfunction]
fn bounding_rect(py: Python<'_>, contour: &Bound<'_, PyAny>) -> PyResult<(i32, i32, u32, u32)> {
    let contour = read_contour(contour)?;
    run(py, "bounding_rect", || {
        Ok(cv_imgproc::bounding_rect(&contour))
    })?
    .ok_or_else(|| value_error("contour", "expected at least 1 point"))
}

/// Compute the smallest convex contour around another, `cv2.convexHull`.
///
/// Args:
///     contour: (N, 2) int32.
///
/// Returns:
///     (M, 2) int32, a subset of the points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> points = np.array([[0, 0], [4, 0], [2, 1], [4, 4], [0, 4]], np.int32)
///     >>> len(imgproc.convex_hull(points))
///     4
#[pyfunction]
fn convex_hull<'py>(py: Python<'py>, contour: &Bound<'py, PyAny>) -> PyResult<Points<'py>> {
    let contour = read_contour(contour)?;
    contour_to_py(
        py,
        run(py, "convex_hull", || Ok(cv_imgproc::convex_hull(&contour)))?,
    )
}

/// Return whether a contour is convex, `cv2.isContourConvex`.
///
/// Args:
///     contour: (N, 2) int32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> imgproc.is_contour_convex(np.array([[0, 0], [4, 0], [2, 1], [4, 4]], np.int32))
///     False
#[pyfunction]
fn is_contour_convex(py: Python<'_>, contour: &Bound<'_, PyAny>) -> PyResult<bool> {
    let contour = read_contour(contour)?;
    run(py, "is_contour_convex", || {
        Ok(cv_imgproc::is_convex(&contour))
    })
}

/// Simplify a contour, `cv2.approxPolyDP`.
///
/// Args:
///     contour: (N, 2) int32.
///     epsilon: largest distance in pixels between the contour and the result.
///     closed: whether the last point is joined to the first.
///
/// Returns:
///     (M, 2) int32, a subset of the points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> square = np.array([[0, 0], [5, 0], [9, 0], [9, 9], [0, 9]], np.int32)
///     >>> len(imgproc.approx_poly_dp(square, 1.0))
///     4
#[pyfunction]
#[pyo3(signature = (contour, epsilon, closed=true))]
fn approx_poly_dp<'py>(
    py: Python<'py>,
    contour: &Bound<'py, PyAny>,
    epsilon: f64,
    closed: bool,
) -> PyResult<Points<'py>> {
    let contour = read_contour(contour)?;
    let out = run(py, "approx_poly_dp", || {
        Ok(cv_imgproc::approx_poly_dp(&contour, epsilon, closed)?)
    })?;
    contour_to_py(py, out)
}

/// Compute the smallest rotated box around a contour, `cv2.minAreaRect`.
///
/// Args:
///     contour: (N, 2) int32, not empty.
///
/// Returns:
///     ((center_x, center_y), (width, height), angle), the angle in degrees. OpenCV may
///     describe the same box with width and height swapped and the angle a quarter turn off.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> diamond = np.array([[5, 0], [10, 5], [5, 10], [0, 5]], np.int32)
///     >>> center, size, angle = imgproc.min_area_rect(diamond)
///     >>> [round(v, 6) for v in (*center, size[0] * size[1])]
///     [5.0, 5.0, 50.0]
#[pyfunction]
fn min_area_rect(py: Python<'_>, contour: &Bound<'_, PyAny>) -> PyResult<RotatedRect> {
    let contour = read_contour(contour)?;
    let count = contour.points.len();
    require("contour", count, count > 0, "at least 1 point")?;
    let r = run(py, "min_area_rect", || {
        Ok(cv_imgproc::min_area_rect(&contour))
    })?;
    Ok((
        (r.center_x, r.center_y),
        (r.width, r.height),
        r.angle.to_degrees(),
    ))
}

/// Fit an ellipse to points, `cv2.fitEllipse`.
///
/// Args:
///     points: (N, 2) float64, at least 5.
///
/// Returns:
///     ((center_x, center_y), (width, height), angle): full axis lengths and the angle in
///     degrees.
///
/// Raises:
///     RuntimeError: no ellipse fits, for example because the points are on a line.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> t = np.linspace(0, 6, 20)
///     >>> points = np.stack([10 + 4 * np.cos(t), 20 + 2 * np.sin(t)], axis=1)
///     >>> center, size, angle = imgproc.fit_ellipse(points)
///     >>> [round(v, 3) for v in (*center, *sorted(size))]
///     [10.0, 20.0, 4.0, 8.0]
#[pyfunction]
fn fit_ellipse(py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<RotatedRect> {
    let points = points2("points", points)?;
    require(
        "points",
        points.len(),
        points.len() >= 5,
        "at least 5 points",
    )?;
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(value_error("points", "expected finite coordinates"));
    }
    let ellipse = run(py, "fit_ellipse", || {
        let points: Vec<Point2<f64>> = points.into_iter().map(Into::into).collect();
        cv_imgproc::fit_ellipse::fit_ellipse(&points)
            .ok_or_else(|| Error::Runtime("fit_ellipse: no ellipse fits the points".into()))
    })?;
    Ok((
        (ellipse.center.x, ellipse.center.y),
        ellipse.size,
        ellipse.angle,
    ))
}

/// Compute the moments of the area inside a contour, `cv2.moments`.
///
/// Args:
///     contour: (N, 2) int32.
///
/// Returns:
///     A dict of floats: "m00" to "m03" and the central moments "mu20" to "mu03".
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], np.int32)
///     >>> m = imgproc.moments(square)
///     >>> m["m00"], m["m10"] / m["m00"]
///     (16.0, 2.0)
#[pyfunction]
fn moments<'py>(py: Python<'py>, contour: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let contour = read_contour(contour)?;
    let m = run(py, "moments", || Ok(cv_imgproc::moments(&contour)))?;
    let out = PyDict::new(py);
    for (name, value) in [
        ("m00", m.m00),
        ("m10", m.m10),
        ("m01", m.m01),
        ("m20", m.m20),
        ("m11", m.m11),
        ("m02", m.m02),
        ("m30", m.m30),
        ("m21", m.m21),
        ("m12", m.m12),
        ("m03", m.m03),
        ("mu20", m.mu20),
        ("mu11", m.mu11),
        ("mu02", m.mu02),
        ("mu30", m.mu30),
        ("mu21", m.mu21),
        ("mu12", m.mu12),
        ("mu03", m.mu03),
    ] {
        out.set_item(name, value)?;
    }
    Ok(out)
}

/// Number the white shapes in a binary image, `cv2.connectedComponentsWithStats`.
///
/// Args:
///     image: (H, W) uint8; pixels that are not 0 are white.
///     connectivity: 8, or 4 to not connect over corners.
///
/// Returns:
///     (labels, stats, centroids): (H, W) int32 with 0 for the background; (L, 5) int32 with
///     left, top, width, height and area; (L, 2) float64 with x and y. Row i of the last two
///     describes label i; row 0 is the background. Labels are
///     numbered in the order in which rows from the top meet the shapes.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((4, 6), np.uint8)
///     >>> image[1:3, 1:3], image[0, 5] = 255, 255
///     >>> labels, stats, centroids = imgproc.connected_components(image)
///     >>> stats[labels[1, 1]]
///     array([1, 1, 2, 2, 4], dtype=int32)
#[pyfunction]
#[pyo3(signature = (image, connectivity=8))]
#[allow(clippy::type_complexity)]
fn connected_components<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    connectivity: u8,
) -> PyResult<(
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let image = read_tensor::<u8>("image", image, "(H, W) or (H, W, 1)")?;
    require(
        "connectivity",
        connectivity,
        connectivity == 4 || connectivity == 8,
        "4 or 8",
    )?;
    let width = image.shape.width;
    let (labels, boxes, centroids) = run(py, "connected_components", || {
        let r = cv_imgproc::connected_components_with_stats_tensor(&image, connectivity)?;
        let labels: Vec<i32> = r.labels.as_slice()?.iter().map(|&l| l as i32).collect();
        let (background, centroid) = background_stats(&labels, width);
        let boxes: Vec<[i32; 5]> = std::iter::once(background)
            .chain(
                r.stats
                    .iter()
                    .map(|s| [s.left, s.top, s.width, s.height, s.area].map(|v| v as i32)),
            )
            .collect();
        let centroids: Vec<[f64; 2]> = std::iter::once(centroid)
            .chain(r.stats.iter().map(|s| [s.centroid_x, s.centroid_y]))
            .collect();
        Ok((labels, boxes, centroids))
    })?;
    Ok((
        array2(py, labels, width)?,
        rows(py, boxes)?,
        rows(py, centroids)?,
    ))
}

/// Box, area and centroid of label 0, which cv-imgproc leaves out. Zeros and a
/// NaN centroid when no pixel is background.
fn background_stats(labels: &[i32], width: usize) -> ([i32; 5], [f64; 2]) {
    let (mut left, mut right, mut top, mut bottom) = (usize::MAX, 0, usize::MAX, 0);
    let (mut area, mut sum_x, mut sum_y) = (0usize, 0usize, 0usize);
    for (y, row) in labels.chunks_exact(width).enumerate() {
        for (x, _) in row.iter().enumerate().filter(|&(_, &label)| label == 0) {
            (left, right) = (left.min(x), right.max(x));
            (top, bottom) = (top.min(y), y);
            (area, sum_x, sum_y) = (area + 1, sum_x + x, sum_y + y);
        }
    }
    if area == 0 {
        return ([0; 5], [f64::NAN; 2]);
    }
    let stats = [left, top, right - left + 1, bottom - top + 1, area].map(|v| v as i32);
    (
        stats,
        [sum_x as f64 / area as f64, sum_y as f64 / area as f64],
    )
}

/// Compute the distance of every pixel to the nearest 0 pixel, `cv2.distanceTransform`.
///
/// Args:
///     image: (H, W) uint8.
///     metric: "l2" (exact Euclidean), "l1" or "chessboard".
///
/// Returns:
///     (H, W) float32.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.ones((1, 5), np.uint8)
///     >>> image[0, 0] = 0
///     >>> imgproc.distance_transform(image)
///     array([[0., 1., 2., 3., 4.]], dtype=float32)
#[pyfunction]
#[pyo3(signature = (image, metric="l2"))]
fn distance_transform<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    metric: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let metric = choice(
        "metric",
        metric,
        &[
            ("l2", DistanceType::L2),
            ("l1", DistanceType::L1),
            ("chessboard", DistanceType::Chessboard),
        ],
    )?;
    let image = Gray::read("image", image)?.image;
    let distances = run(py, "distance_transform", || {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let mask = image.as_raw().iter().map(|&v| f32::from(v)).collect();
        let mask = CpuTensor::from_vec(mask, TensorShape::new(1, h, w))?;
        Ok(cv_imgproc::distance_transform(&mask, metric)?
            .as_slice()?
            .to_vec())
    })?;
    array2(py, distances, image.width() as usize)
}

/// Find straight lines in an edge image, `cv2.HoughLines`.
///
/// Args:
///     edges: (H, W) uint8, for example from `canny`; pixels that are not 0 vote.
///     rho: resolution of the distance in pixels.
///     theta: resolution of the angle in radians.
///     threshold: number of votes a line needs.
///
/// Returns:
///     (N, 2) float32 of (rho, theta), the most votes first: the line
///     x cos(theta) + y sin(theta) = rho.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> edges = np.zeros((50, 50), np.uint8)
///     >>> edges[:, 20] = 255
///     >>> imgproc.hough_lines(edges, 1, np.pi / 180, 45)[0]
///     array([20.,  0.], dtype=float32)
#[pyfunction]
fn hough_lines<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    rho: f32,
    theta: f32,
    threshold: u32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let edges = Gray::read("edges", edges)?.image;
    let lines = run(py, "hough_lines", || {
        Ok(hough::hough_lines_ctx(
            &edges,
            rho,
            theta,
            threshold,
            &*group()?,
        )?)
    })?;
    rows(py, lines.iter().map(|l| [l.rho, l.theta]))
}

/// Find straight line segments in an edge image, `cv2.HoughLinesP`.
///
/// Args:
///     edges: (H, W) uint8, for example from `canny`; pixels that are not 0 vote.
///     rho, theta, threshold: see `hough_lines`.
///     min_line_length: drop segments shorter than this, in pixels.
///     max_line_gap: join segments that are this close, in pixels.
///
/// Returns:
///     (N, 4) float32 of (x1, y1, x2, y2) in whole pixels.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> edges = np.zeros((50, 50), np.uint8)
///     >>> edges[10, 5:40] = 255
///     >>> segments = imgproc.hough_lines_p(edges, 1, np.pi / 180, 20, min_line_length=20)
///     >>> sorted(segments[0].tolist())
///     [5.0, 10.0, 10.0, 39.0]
#[pyfunction]
#[pyo3(signature = (edges, rho, theta, threshold, min_line_length=0.0, max_line_gap=0.0))]
fn hough_lines_p<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    rho: f32,
    theta: f32,
    threshold: u32,
    min_line_length: f32,
    max_line_gap: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let edges = Gray::read("edges", edges)?.image;
    for (name, v) in [
        ("min_line_length", min_line_length),
        ("max_line_gap", max_line_gap),
    ] {
        require(
            name,
            v,
            (0.0..1e9).contains(&v),
            "a number that is not negative",
        )?;
    }
    let segments = run(py, "hough_lines_p", || {
        Ok(hough::hough_lines_p(
            &edges,
            rho,
            theta,
            threshold,
            min_line_length,
            max_line_gap,
        )?)
    })?;
    rows(py, segments.iter().map(|s| [s.x1, s.y1, s.x2, s.y2]))
}

/// Find circles in a gray image, `cv2.HoughCircles` with `HOUGH_GRADIENT`.
///
/// Args:
///     image: (H, W) uint8. Edges are found inside, so do not run `canny` first.
///     dp: pixels per cell of the grid that centres are counted in, at least 1.
///     min_dist: least distance between two centres, in pixels.
///     canny_threshold: the upper threshold of `canny`; the lower one is half of it.
///     threshold: votes that the centre and the radius must exceed.
///     min_radius, max_radius: in pixels; a `max_radius` of 0 is the longer image side.
///
/// Returns:
///     (N, 4) float32 of (x, y, radius, votes), the most votes first. The centre of a
///     circle around pixel (30, 40) is (30.5, 40.5), as in OpenCV.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> y, x = np.mgrid[:64, :64]
///     >>> disk = np.uint8((x - 30) ** 2 + (y - 40) ** 2 <= 196) * 255
///     >>> circles = imgproc.hough_circles(disk, threshold=12, min_radius=5, max_radius=30)
///     >>> circles[0, :2]
///     array([30.5, 40.5], dtype=float32)
#[pyfunction]
#[pyo3(signature = (
    image, dp=1.0, min_dist=10.0, canny_threshold=100, threshold=100, min_radius=0, max_radius=0
))]
#[allow(clippy::too_many_arguments)]
fn hough_circles<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    dp: f32,
    min_dist: f32,
    canny_threshold: u32,
    threshold: u32,
    min_radius: u32,
    max_radius: u32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let image = Gray::read("image", image)?.image;
    let params = hough::HoughCirclesParams {
        dp,
        min_dist,
        canny_threshold,
        acc_threshold: threshold,
        min_radius,
        max_radius,
    };
    let circles = run(py, "hough_circles", || {
        Ok(hough::hough_circles_with_params_ctx(
            &image,
            &params,
            &*group()?,
        )?)
    })?;
    rows(
        py,
        circles.iter().map(|c| [c.cx, c.cy, c.r, c.score as f32]),
    )
}

/// Move corners to their exact position, `cv2.cornerSubPix`.
///
/// Args:
///     image: (H, W) uint8.
///     corners: (N, 2) float64, approximate (x, y).
///     window: half the size (x, y) of the area to look at, (5, 5) for 11 x 11 pixels; at
///         most the size of the image.
///     max_iterations: the most steps per corner.
///     epsilon: stop when a step is smaller than this, in pixels.
///
/// Returns:
///     (N, 2) float64.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import imgproc
///     >>> image = np.zeros((20, 20), np.uint8)
///     >>> image[10:, 10:] = 255
///     >>> refined = imgproc.corner_subpix(image, np.array([[11.0, 9.0]]), (4, 4))
///     >>> bool(np.abs(refined - 9.5).max() < 0.2)
///     True
#[pyfunction]
#[pyo3(signature = (image, corners, window=(5, 5), max_iterations=30, epsilon=0.01))]
fn corner_subpix<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    window: (usize, usize),
    max_iterations: usize,
    epsilon: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let image = Gray::read("image", image)?.image;
    let corners = points2("corners", corners)?;
    let (width, height) = (image.width() as usize, image.height() as usize);
    if window.0 > width || window.1 > height {
        let (expected, got) = ((width, height), window);
        return Err(value_error(
            "window",
            format!("expected at most {expected:?}, the size of the image, got {got:?}"),
        ));
    }
    let criteria = cv_imgproc::SubpixCriteria {
        max_iters: Some(max_iterations),
        epsilon: Some(epsilon),
    };
    let refined = run(py, "corner_subpix", || -> Result<Vec<[f64; 2]>> {
        let mut corners: Vec<Point2<f64>> = corners.into_iter().map(Into::into).collect();
        cv_imgproc::corner_subpix_with(&image, &mut corners, window, None, criteria)?;
        Ok(corners.into_iter().map(Into::into).collect())
    })?;
    rows(py, refined)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::functions!(
        m,
        find_contours,
        contour_area,
        arc_length,
        bounding_rect,
        convex_hull,
        is_contour_convex,
        approx_poly_dp,
        min_area_rect,
        fit_ellipse,
        moments,
        connected_components,
        distance_transform,
        hough_lines,
        hough_lines_p,
        hough_circles,
        corner_subpix,
    );
    Ok(())
}
