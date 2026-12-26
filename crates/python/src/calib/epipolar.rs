//! What the matrices of two and more views say about points and motions.

use cv_calib3d::{TwoViewConfig, TwoViewModel};
use nalgebra::Matrix3x4;
use numpy::PyArray3;

use super::*;
use crate::helpers::{read, read_f64};

/// Kind of motion, pose if it is known, and inliers.
type Geometry<'py> = (&'static str, Option<Matrix<'py>>, Mask<'py>);

/// Find the motions between two views of a plane from their homography,
/// `cv2.decomposeHomographyMat`.
///
/// Args:
///     homography: (3, 3) float64 from `find_homography`, from the first image to the second.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     points1: (N, 2) float32 or float64, pixels of the first image on the plane, without
///         outliers. Only motions that put all of them before the camera are returned, which
///         leaves one or two, as `cv2.filterHomographyDecompByVisibleRefpoints` does.
///
/// Returns:
///     (poses, normals): (S, 4, 4) float64, from the frame of the first camera to that of the
///     second, with the translation in units of the distance from the first camera to the
///     plane; and (S, 3) float64, the direction from the first camera straight to the plane.
///     S is 4 without `points1`. If the camera only turned, S is 1 and the normal is 0.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> wall = np.array([[-1.0, -1, 4], [1, -1, 4], [1, 1, 4], [-1, 1, 4], [0, 0.5, 4]])
///     >>> moved = np.eye(4)
///     >>> moved[0, 3] = -1  # a quarter of the distance to the wall
///     >>> points1 = calib.project_points(wall, np.eye(4), K)
///     >>> homography, _ = calib.find_homography(points1, calib.project_points(wall, moved, K))
///     >>> poses, normals = calib.decompose_homography(homography, K, points1)
///     >>> right = np.argmax(normals[:, 2])
///     >>> poses[right, :3, 3].round(4) + 0.0
///     array([-0.25,  0.  ,  0.  ])
#[pyfunction]
#[pyo3(signature = (homography, camera_matrix, points1=None))]
pub(super) fn decompose_homography<'py>(
    py: Python<'py>,
    homography: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    points1: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Matrix<'py>)> {
    let homography = matrix::<3, 3>("homography", homography)?;
    let camera = camera(camera_matrix, (0, 0))?;
    let points = points1.map(|p| points_f64::<2>("points1", p)).transpose()?;
    let motions = run(py, "decompose_homography", || {
        let motions = cv_calib3d::decompose_homography(&homography, &camera)?;
        Ok::<_, Error>(match points {
            Some(points) => cv_calib3d::visible_homography_motions(&motions, &points, &camera)?,
            None => motions,
        })
    })?;
    let poses = motions
        .iter()
        .map(|m| Pose::new(m.rotation, m.translation).matrix());
    let normals = motions.iter().map(|m| m.normal.into());
    Ok((poses_to_py(py, poses)?, rows(py, normals)?))
}

/// Find the motion between two images, whether the scene is flat or not.
///
/// An essential matrix fits a flat scene, or a camera that only turned, in many ways, and the
/// pose from `recover_pose` is then wrong without a sign of it. This function compares an
/// essential matrix, a homography and a rotation. OpenCV has no such function.
///
/// Args:
///     points1, points2: (N, 2) float32 or float64 matching pixels, of which some may be wrong.
///         Take the lens out first, see `undistort_points`.
///     camera_matrix: (3, 3) float64 pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
///     camera_matrix2: that of the second image, None if it is the same.
///     threshold: largest distance in pixels of a right match from the epipolar line.
///     confidence: probability of having tried a sample of right points only.
///     max_iterations: bound on the number of samples for each model.
///     min_inliers: fewest matches that must agree.
///
/// Returns:
///     None if no model explains the matches, otherwise (kind, pose, inliers). kind is
///     "general", "planar" if the scene is flat, or "rotation" if the camera did not move; then
///     nothing can be triangulated. The pose is (4, 4) float64, from the frame of the first
///     camera to that of the second, with a translation of length 1, or 0 for a rotation. It is
///     None if two motions explain a flat scene equally well; `decompose_homography` gives
///     both. inliers is (N,) bool. The same input gives the same result.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> scene = np.random.default_rng(0).uniform([-1, -1, 3], [1, 1, 6], (40, 3))
///     >>> moved = np.eye(4)
///     >>> moved[0, 3] = -0.5
///     >>> points1 = calib.project_points(scene, np.eye(4), K)
///     >>> points2 = calib.project_points(scene, moved, K)
///     >>> kind, pose, inliers = calib.two_view_geometry(points1, points2, K)
///     >>> kind, pose[:3, 3].round(3) + 0.0, int(inliers.sum())
///     ('general', array([-1.,  0.,  0.]), 40)
#[pyfunction]
#[pyo3(signature = (
    points1, points2, camera_matrix, camera_matrix2=None, threshold=1.5, confidence=0.999,
    max_iterations=1000, min_inliers=15
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn two_view_geometry<'py>(
    py: Python<'py>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
    camera_matrix: &Bound<'py, PyAny>,
    camera_matrix2: Option<&Bound<'py, PyAny>>,
    threshold: f64,
    confidence: f64,
    max_iterations: usize,
    min_inliers: usize,
) -> PyResult<Option<Geometry<'py>>> {
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 0)?;
    let camera1 = camera(camera_matrix, (0, 0))?;
    let camera2 = match camera_matrix2 {
        Some(k) => read_camera("camera_matrix2", k, (0, 0))?,
        None => camera1,
    };
    let options = robust(threshold, confidence, max_iterations, "msac")?;
    let defaults = TwoViewConfig::default();
    let config = TwoViewConfig {
        epipolar_threshold_px: threshold,
        homography_threshold_px: threshold * defaults.homography_threshold_px
            / defaults.epipolar_threshold_px,
        essential_iterations: options.max_iterations,
        homography_iterations: options.max_iterations,
        confidence: options.confidence,
        min_inliers,
        ..defaults
    };
    let geometry = run(py, "two_view_geometry", || {
        let geometry =
            cv_calib3d::estimate_two_view_geometry(&first, &second, &camera1, &camera2, &config)?;
        Ok::<_, Error>(geometry)
    })?;
    let Some(geometry) = geometry else {
        return Ok(None);
    };
    let kind = match geometry.model {
        TwoViewModel::General => "general",
        TwoViewModel::Planar => "planar",
        TwoViewModel::PureRotation => "rotation",
    };
    let pose = geometry.pose.map(|p| matrix_to_py(py, &p.matrix()));
    Ok(Some((
        kind,
        pose.transpose()?,
        array1(py, geometry.inliers),
    )))
}

/// Find the lines on which points of one image lie in the other,
/// `cv2.computeCorrespondEpilines`.
///
/// Args:
///     points: (N, 2) float32 or float64 pixels without distortion.
///     fundamental: (3, 3) float64 with x2 @ F @ x1 = 0, see `find_fundamental_matrix`.
///     image: 1 if the points are of the first image and the lines of the second, 2 for the
///         other way round.
///
/// Returns:
///     (N, 3) float64 rows [a, b, c] with a * x + b * y + c = 0 on the line. As a² + b² = 1,
///     the left side is the distance of any other pixel. NaN for a point at the epipole.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> sideways = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # points stay on their row
///     >>> calib.epipolar_lines(np.array([[30.0, 40.0]]), sideways)
///     array([[ 0., -1., 40.]])
#[pyfunction]
#[pyo3(signature = (points, fundamental, image=1))]
pub(super) fn epipolar_lines<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    fundamental: &Bound<'py, PyAny>,
    image: i64,
) -> PyResult<Matrix<'py>> {
    let points = points_f64::<2>("points", points)?;
    let mut fundamental = matrix::<3, 3>("fundamental", fundamental)?;
    if require("image", image, matches!(image, 1 | 2), "1 or 2")? == 2 {
        fundamental.transpose_mut();
    }
    let lines = run(py, "epipolar_lines", || {
        Ok::<_, Error>(cv_calib3d::epipolar_lines(&points, &fundamental))
    })?;
    rows(py, lines.into_iter().map(Into::into))
}

/// Measure how far matches are from agreeing with a fundamental matrix, the root of
/// `cv2.sampsonDistance`.
///
/// Args:
///     fundamental: (3, 3) float64 with x2 @ F @ x1 = 0, see `find_fundamental_matrix`.
///     points1, points2: (N, 2) float32 or float64 matching pixels without distortion.
///
/// Returns:
///     (N,) float64, in pixels: about how far the two points of a match must move, taken
///     together, to agree. This is the distance to which `threshold` applies in
///     `find_fundamental_matrix`.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> sideways = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # points stay on their row
///     >>> points1, points2 = np.array([[30.0, 40.0]]), np.array([[10.0, 42.0]])
///     >>> calib.sampson_distances(sideways, points1, points2).round(4)  # each by 1 pixel
///     array([1.4142])
#[pyfunction]
pub(super) fn sampson_distances<'py>(
    py: Python<'py>,
    fundamental: &Bound<'py, PyAny>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let fundamental = matrix::<3, 3>("fundamental", fundamental)?;
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 0)?;
    let distances = run(py, "sampson_distances", || {
        let distances = cv_calib3d::sampson_distances(&fundamental, &first, &second)?;
        Ok::<_, Error>(distances)
    })?;
    Ok(array1(py, distances))
}

/// Move matching points as little as possible so that they agree with a fundamental matrix,
/// `cv2.correctMatches`.
///
/// The rays of such points meet, so `triangulate_points` then gives the points that are best
/// for noise in both images.
///
/// Args:
///     fundamental: (3, 3) float64 with x2 @ F @ x1 = 0, see `find_fundamental_matrix`.
///     points1, points2: (N, 2) float32 or float64 matching pixels without distortion.
///
/// Returns:
///     (points1, points2), each (N, 2) float64, with the least sum of squared distances to the
///     input, also for wrong matches and close to the epipoles. A row is NaN if no finite move is
///     enough, which takes a matrix that is not a fundamental matrix.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> sideways = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # points stay on their row
///     >>> points1, points2 = np.array([[30.0, 40.0]]), np.array([[10.0, 42.0]])
///     >>> calib.correct_matches(sideways, points1, points2)
///     (array([[30., 41.]]), array([[10., 41.]]))
#[pyfunction]
pub(super) fn correct_matches<'py>(
    py: Python<'py>,
    fundamental: &Bound<'py, PyAny>,
    points1: &Bound<'py, PyAny>,
    points2: &Bound<'py, PyAny>,
) -> PyResult<(Matrix<'py>, Matrix<'py>)> {
    let fundamental = matrix::<3, 3>("fundamental", fundamental)?;
    let (first, second) = read_pairs(("points1", points1), ("points2", points2), 0)?;
    let (first, second) = run(py, "correct_matches", || {
        let corrected = cv_calib3d::correct_matches(&fundamental, &first, &second)?;
        Ok::<_, Error>(corrected)
    })?;
    Ok((
        rows(py, first.iter().map(|p| [p.x, p.y]))?,
        rows(py, second.iter().map(|p| [p.x, p.y]))?,
    ))
}

/// Find the points that any number of cameras see.
///
/// Args:
///     projections: (V, 3, 4) float64, camera_matrix @ pose[:3] of each camera.
///     points: (V, N, 2) float32 or float64, the pixels of the N points in each of the V images,
///         without distortion, and NaN where an image does not show the point.
///
/// Returns:
///     (N, 3) float32, the points with the least squared distances in the images. A row is NaN
///     if fewer than two images show the point, if its rays are parallel, or if the cameras that
///     see it all stand at one place. As in `triangulate_points`, a point may lie behind a camera
///     if its pixels are wrong.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> poses = np.tile(np.eye(4), (3, 1, 1))
///     >>> poses[:, 0, 3] = [0, -0.5, -1]
///     >>> scene = np.array([[0.2, 0.1, 4.0], [0.5, 0, 5]])
///     >>> points = np.array([calib.project_points(scene, pose, K) for pose in poses])
///     >>> points[2, 0] = np.nan  # the last image does not show the first point
///     >>> calib.triangulate_tracks(K @ poses[:, :3], points).round(4) + 0.0
///     array([[0.2, 0.1, 4. ],
///            [0.5, 0. , 5. ]], dtype=float32)
#[pyfunction]
pub(super) fn triangulate_tracks<'py>(
    py: Python<'py>,
    projections: &Bound<'py, PyAny>,
    points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let projections = read::<f64>("projections", projections, "(V, 3, 4)")?.data;
    if !projections.iter().all(|v| v.is_finite()) {
        return Err(value_error("projections", "expected finite values"));
    }
    let projections: Vec<Matrix3x4<f64>> = projections
        .as_chunks::<12>()
        .0
        .iter()
        .map(|m| Matrix3x4::from_row_slice(m))
        .collect();
    let points = read_f64("points", points, "(V, N, 2)")?;
    let (views, count) = (points.shape[0], points.shape[1]);
    if views != projections.len() {
        let expected = format!(
            "one image for each of the {} projections",
            projections.len()
        );
        return Err(value_error(
            "points",
            format!("expected {expected}, got {views}"),
        ));
    }
    let found = run(py, "triangulate_tracks", || {
        let pixels = points.data.as_chunks::<2>().0;
        let track = |i: usize| {
            (0..views)
                .map(|view| (view, Point2::from(pixels[view * count + i])))
                .filter(|(_, p)| p.x.is_finite() && p.y.is_finite())
                .collect()
        };
        let tracks: Vec<Vec<cv_calib3d::Sighting>> = (0..count).map(track).collect();
        Ok::<_, Error>(cv_calib3d::triangulate_tracks(&projections, &tracks))
    })?;
    let row =
        |p: Option<Point3<f64>>| p.map_or([f32::NAN; 3], |p| p.coords.map(|v| v as f32).into());
    rows(py, found.into_iter().map(row))
}

/// Split a projection matrix into the camera matrix and the pose,
/// `cv2.decomposeProjectionMatrix`.
///
/// Args:
///     projection: (3, 4) float64, of any scale and sign.
///
/// Returns:
///     (camera_matrix, pose): (3, 3) float64 with a positive diagonal and 1 as the last entry,
///     which OpenCV leaves to the caller; and (4, 4) float64, from the world to the camera.
///     The entry [0, 1] of the camera matrix is the skew. Set it to 0 if it is small, as the
///     other functions have no use for it.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import calib
///     >>> K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
///     >>> pose = np.eye(4)
///     >>> pose[:3, 3] = [1, 2, 3]
///     >>> camera_matrix, found = calib.decompose_projection(-2 * K @ pose[:3])
///     >>> bool(np.allclose(camera_matrix, K)), bool(np.allclose(found, pose))
///     (True, True)
#[pyfunction]
pub(super) fn decompose_projection<'py>(
    py: Python<'py>,
    projection: &Bound<'py, PyAny>,
) -> PyResult<(Matrix<'py>, Matrix<'py>)> {
    let projection = matrix::<3, 4>("projection", projection)?;
    let (camera, pose) = run(py, "decompose_projection", || {
        Ok::<_, Error>(cv_calib3d::decompose_projection(&projection)?)
    })?;
    Ok((
        matrix_to_py(py, &camera)?,
        matrix_to_py(py, &pose.matrix())?,
    ))
}
