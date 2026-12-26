//! Both poses of a flat target.

use crate::{Result, solve_dlt_homography, undistort_points};
use cv_core::{CameraIntrinsics, Error, LensModel, Pose};
use nalgebra::{Matrix2, Matrix3, Point2, Point3, Rotation3, Vector2, Vector3};

/// How far the points of a target may lie from a plane, as a fraction of its
/// extent, for [`solve_pnp_ippe`].
const MAX_THICKNESS: f64 = 1e-3;

/// A pose of a flat target and how well it fits its image.
#[derive(Debug, Clone, Copy)]
pub struct PlanarPose {
    /// From the frame of the target to that of the camera.
    pub pose: Pose,
    /// Root mean square of the distances between the pixels and the projected
    /// points. OpenCV's `reprojectionError` averages over the coordinates
    /// instead and is smaller by the square root of 2.
    pub rms_error: f64,
}

/// Finds the two poses of a flat target from at least four points, the better
/// one first, as OpenCV's `solvePnPGeneric` with `SOLVEPNP_IPPE`.
///
/// A small or distant flat target looks almost the same when it is tilted the
/// other way about the line of sight. This method returns both poses in closed
/// form, from the change of the homography at the centre of the target; see
/// Collins and Bartoli, "Infinitesimal Plane-Based Pose Estimation", IJCV 2014.
/// If the errors of the two are close, the image alone does not tell which is
/// right. If only one of them has the whole target in front of the camera, it
/// is returned twice.
///
/// The poses are not refined; [`solve_pnp_refine_lens`](crate::solve_pnp_refine_lens)
/// does that. The plane of the target may have any place in its frame.
///
/// # Errors
/// Fewer than four points, points that are not finite, not in one plane or all
/// on one line, pixels that the lens cannot undistort, or pixels that are not a
/// view of the target from one side.
///
/// ```
/// use cv_calib3d::{project_points_with_distortion, solve_pnp_ippe};
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use nalgebra::{Point3, Rotation3, Vector3};
///
/// let k = CameraIntrinsics::new(800.0, 800.0, 320.0, 240.0, 640, 480);
/// let square = [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]
///     .map(|[x, y]| Point3::new(0.05 * x, 0.05 * y, 0.0));
/// let tilt = Rotation3::from_euler_angles(2.7, 0.0, 0.0).into_inner();
/// let truth = Pose::new(tilt, Vector3::new(0.1, 0.0, 1.0));
/// let pixels = project_points_with_distortion(&square, &k, &truth, &Distortion::none()).unwrap();
///
/// let [best, other] = solve_pnp_ippe(&square, &pixels, &k, &Distortion::none()).unwrap();
/// assert!(best.pose.rotation.angle_to(&truth.rotation) < 1e-6);
/// // Tilted by 25 degrees the other way, the square fits to less than two pixels.
/// assert!(other.pose.rotation.angle_to(&truth.rotation) > 0.8);
/// // `cv2.solvePnPGeneric` says 1.214638, which is this over the square root of 2.
/// assert!(best.rms_error < 1e-6 && (other.rms_error - 1.717757).abs() < 1e-5);
/// ```
pub fn solve_pnp_ippe<L: LensModel>(
    object_points: &[Point3<f64>],
    image_points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
    lens: &L,
) -> Result<[PlanarPose; 2]> {
    if object_points.len() != image_points.len() || object_points.len() < 4 {
        return Err(Error::InvalidInput(format!(
            "solve_pnp_ippe: needs at least 4 points and a pixel for each, got {} and {}",
            object_points.len(),
            image_points.len()
        )));
    }
    let (origin, axes) = plane_of(object_points)?;
    let flat: Vec<[f64; 2]> = object_points
        .iter()
        .map(|p| {
            let q = axes.tr_mul(&(p.coords - origin));
            [q.x, q.y]
        })
        .collect();
    let rays: Vec<[f64; 2]> = undistort_points(image_points, intrinsics, lens)?
        .iter()
        .map(|p| {
            [
                (p.x - intrinsics.cx) / intrinsics.fx,
                (p.y - intrinsics.cy) / intrinsics.fy,
            ]
        })
        .collect();

    let measured = |rotation: Matrix3<f64>| -> Option<PlanarPose> {
        let shift = best_shift(&rotation, &flat, &rays)?;
        // The plane's own frame has to go: x = r (axes' (p - origin)) + shift.
        let rotation = rotation * axes.transpose();
        let pose = Pose::new(rotation, shift - rotation * origin);
        let mut sum = 0.0;
        for (p, seen) in object_points.iter().zip(image_points) {
            let p = pose.rotation * p.coords + pose.translation;
            if p.z <= 0.0 {
                return None;
            }
            let (x, y) = lens.distort(p.x / p.z, p.y / p.z);
            let pixel = Point2::new(
                intrinsics.fx * x + intrinsics.cx,
                intrinsics.fy * y + intrinsics.cy,
            );
            sum += (pixel - seen).norm_squared();
        }
        let rms_error = (sum / object_points.len() as f64).sqrt();
        rms_error
            .is_finite()
            .then_some(PlanarPose { pose, rms_error })
    };
    let poses = solve_dlt_homography(&flat, &rays)
        .and_then(|h| both_rotations(&h))
        .map(|rotations| rotations.map(measured));
    match poses {
        Some([Some(a), Some(b)]) if b.rms_error < a.rms_error => Ok([b, a]),
        Some([Some(a), Some(b)]) => Ok([a, b]),
        // Seen at a grazing angle, the other tilt reaches behind the camera.
        Some([Some(a), None] | [None, Some(a)]) => Ok([a, a]),
        _ => Err(Error::AlgorithmError(
            "solve_pnp_ippe: the pixels are not a view of the flat target from one side".into(),
        )),
    }
}

/// The centroid of the points, and the axes of their plane and its normal as
/// the columns of a rotation.
fn plane_of(points: &[Point3<f64>]) -> Result<(Vector3<f64>, Matrix3<f64>)> {
    let refuse = |what: &str| Err(Error::InvalidInput(format!("solve_pnp_ippe: {what}")));
    let centroid = points.iter().map(|p| p.coords).sum::<Vector3<f64>>() / points.len() as f64;
    let mut scatter = Matrix3::zeros();
    for p in points {
        let d = p.coords - centroid;
        scatter += d * d.transpose();
    }
    if !scatter.iter().all(|v| v.is_finite()) {
        return refuse("a point is not finite");
    }
    // A target in the plane z = 0 keeps its own axes.
    if points.iter().all(|p| p.z == points[0].z) {
        let spread = scatter.fixed_view::<2, 2>(0, 0).into_owned();
        if spread.determinant() <= 1e-12 * spread.trace().powi(2) {
            return refuse("the points are on a line");
        }
        return Ok((centroid, Matrix3::identity()));
    }
    let eigen = scatter.symmetric_eigen();
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));
    let [long, middle, thin] = order.map(|i| eigen.eigenvalues[i].max(0.0));
    if middle <= 1e-12 * long {
        return refuse("the points are on a line");
    }
    if thin > MAX_THICKNESS * MAX_THICKNESS * long {
        return refuse("the points are not in one plane");
    }
    let x = eigen.eigenvectors.column(order[0]).into_owned();
    let y = eigen.eigenvectors.column(order[1]).into_owned();
    Ok((centroid, Matrix3::from_columns(&[x, y, x.cross(&y)])))
}

/// The two rotations with which a plane moves in the image, around its origin,
/// as the homography from the plane to the rays says.
fn both_rotations(h: &Matrix3<f64>) -> Option<[Matrix3<f64>; 2]> {
    let h = h / h[(2, 2)];
    let centre = Vector2::new(h[(0, 2)], h[(1, 2)]);
    let jacobian = h.fixed_view::<2, 2>(0, 0) - centre * h.fixed_view::<1, 2>(2, 0);

    // For a camera that looks at the origin of the plane, the derivative is the
    // upper left part of the rotation, divided by the depth.
    let sight = Vector3::new(centre.x, centre.y, 1.0);
    let to_sight = Rotation3::rotation_between(&Vector3::z(), &sight)?.into_inner();
    let onto_image = Matrix2::from_fn(|r, c| to_sight[(r, c)] - centre[r] * to_sight[(2, c)]);
    let scaled = onto_image.try_inverse()? * jacobian;
    if !scaled.iter().all(|v| v.is_finite()) {
        return None;
    }
    let part = scaled / scaled.svd(false, false).singular_values.max();
    if !part.iter().all(|v| v.is_finite()) {
        return None;
    }

    // The columns of a rotation have length 1 and are perpendicular. That gives
    // the rest of the first two columns, but not the sign of both together.
    let rest = Matrix2::identity() - part.transpose() * part;
    let row = Vector2::new(
        rest[(0, 0)].max(0.0).sqrt(),
        rest[(1, 1)].max(0.0).sqrt().copysign(rest[(0, 1)]),
    );
    Some([row, -row].map(|row| {
        let x = Vector3::new(part[(0, 0)], part[(1, 0)], row.x);
        let y = Vector3::new(part[(0, 1)], part[(1, 1)], row.y);
        to_sight * Matrix3::from_columns(&[x, y, x.cross(&y)])
    }))
}

/// The translation that brings the turned plane points closest to the rays:
/// linear least squares on `x - u z = 0` and `y - v z = 0`.
fn best_shift(
    rotation: &Matrix3<f64>,
    flat: &[[f64; 2]],
    rays: &[[f64; 2]],
) -> Option<Vector3<f64>> {
    let mut left = Matrix3::zeros();
    let mut right = Vector3::zeros();
    for (&[x, y], &[u, v]) in flat.iter().zip(rays) {
        let turned = rotation * Vector3::new(x, y, 0.0);
        for row in [Vector3::new(1.0, 0.0, -u), Vector3::new(0.0, 1.0, -v)] {
            left += row * row.transpose();
            right -= row * row.dot(&turned);
        }
    }
    left.try_inverse().map(|inverse| inverse * right)
}
