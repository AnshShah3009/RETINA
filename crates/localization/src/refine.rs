//! A pose from matches of which some are wrong, and how well they determine it.

use cv_core::{CameraIntrinsics, Pose};
use nalgebra::{
    Matrix2, Matrix2x3, Matrix2x6, Matrix3, Matrix6, Point2, Point3, Rotation3, Vector2, Vector3,
    Vector6,
};

/// Rounds of reweighting. Each is one Gauss-Newton step; more change the pose by less than
/// its uncertainty.
const ROUNDS: usize = 15;

/// How much the variance of a ray of the map exceeds that of a keypoint of the query. The
/// rays bear the errors of the map's poses too. On TUM fr1/room and fr3/office the errors
/// of the query poses are the same within 5 % for 2 to 16.
const RAY_VARIANCE: f64 = 4.0;

/// A landmark and where the query sees it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Match {
    pub object: Point3<f64>,
    pub image: Point2<f64>,
    /// See [`crate::Database::landmark_spread`].
    pub spread: Matrix3<f64>,
}

/// A pose with the standard deviations that the scatter of its matches implies.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Refined {
    pub pose: Pose,
    /// Of the camera centre along the direction where it is known least, in map units.
    pub position_std: f64,
    /// Of the orientation about its least certain axis, in degrees.
    pub rotation_std_deg: f64,
}

impl Refined {
    /// A pose before any refinement.
    pub fn unknown(pose: Pose) -> Self {
        Self {
            pose,
            position_std: f64::INFINITY,
            rotation_std_deg: f64::INFINITY,
        }
    }
}

/// The reprojection error of a match, and how it depends on the pose.
pub(crate) struct Residual {
    /// Projection minus keypoint, in pixels.
    pub error: Vector2<f64>,
    /// Derivative of the error by the landmark in the frame of the camera.
    by_point: Matrix2x3<f64>,
    /// The landmark in the frame of the camera.
    point: Vector3<f64>,
    /// Inverse of the covariance of the error, for keypoints with a variance of one.
    weight: Matrix2<f64>,
}

impl Residual {
    /// `None` behind the camera.
    pub fn new(pose: &Pose, found: &Match, intrinsics: &CameraIntrinsics) -> Option<Self> {
        let point = pose.rotation * found.object.coords + pose.translation;
        if point.z <= 1e-6 {
            return None;
        }
        let (x, y) = (point.x / point.z, point.y / point.z);
        let (fx, fy) = (intrinsics.fx, intrinsics.fy);
        let by_point = Matrix2x3::new(fx, 0.0, -fx * x, 0.0, fy, -fy * y) / point.z;
        let turned = by_point * pose.rotation_matrix();
        let covariance = Matrix2::identity()
            + turned * found.spread * turned.transpose() * (RAY_VARIANCE / (fx * fy).abs());
        Some(Self {
            error: Vector2::new(fx * x + intrinsics.cx, fy * y + intrinsics.cy)
                - found.image.coords,
            by_point,
            point,
            weight: covariance.try_inverse()?,
        })
    }

    /// The squared error in pixels, less where the depth of the landmark is uncertain and
    /// moves its projection. Never more than the plain squared error.
    fn squared(&self) -> f64 {
        self.error.dot(&(self.weight * self.error))
    }
}

/// Minimise the error with Tukey's weights `(1 - e^2 / limit^2)^2`, so that a match loses
/// its say as it nears `limit` pixels rather than all at once.
///
/// `None` if the matches leave a direction of the pose open.
pub(crate) fn refine(
    pose: &Pose,
    matches: &[Match],
    intrinsics: &CameraIntrinsics,
    limit: f64,
) -> Option<Refined> {
    let mut current = *pose;
    for _ in 0..ROUNDS {
        let normal = Normal::new(&current, matches, intrinsics, limit);
        let step = normal.information.cholesky()?.solve(&-normal.gradient);
        if !step.iter().all(|v| v.is_finite()) {
            return None;
        }
        let turn = Rotation3::new(step.fixed_rows::<3>(0).into_owned()).into_inner();
        current = Pose::new(
            turn * current.rotation_matrix(),
            turn * current.translation + step.fixed_rows::<3>(3),
        );
        if step.norm() < 1e-12 {
            break;
        }
    }
    let normal = Normal::new(&current, matches, intrinsics, limit);
    let freedom = 2.0 * normal.weight - 6.0;
    if freedom <= 0.0 {
        return None;
    }
    let covariance = normal.information.cholesky()?.inverse() * (normal.squares / freedom);
    let widest = |start: usize| {
        let block = covariance.fixed_view::<3, 3>(start, start).into_owned();
        block.symmetric_eigenvalues().max().max(0.0).sqrt()
    };
    Some(Refined {
        pose: current,
        // A shift `d` in the frame of the camera moves its centre by as much.
        position_std: widest(3),
        rotation_std_deg: widest(0).to_degrees(),
    })
}

/// The normal equations of the weighted error.
///
/// The parameters are a small turn `w` and shift `d` in the frame of the camera:
/// `x_cam' = exp(w) x_cam + d`.
struct Normal {
    information: Matrix6<f64>,
    gradient: Vector6<f64>,
    /// Sums of the weights and of the weighted squared errors.
    weight: f64,
    squares: f64,
}

impl Normal {
    fn new(pose: &Pose, matches: &[Match], intrinsics: &CameraIntrinsics, limit: f64) -> Self {
        let mut sums = Self {
            information: Matrix6::zeros(),
            gradient: Vector6::zeros(),
            weight: 0.0,
            squares: 0.0,
        };
        for found in matches {
            let Some(residual) = Residual::new(pose, found, intrinsics) else {
                continue;
            };
            let squared = residual.squared();
            let rest = (1.0 - squared / (limit * limit)).max(0.0);
            let weight = rest * rest;
            if weight == 0.0 {
                continue;
            }
            let mut jacobian = Matrix2x6::zeros();
            jacobian
                .fixed_view_mut::<2, 3>(0, 0)
                .copy_from(&(residual.by_point * -residual.point.cross_matrix()));
            jacobian
                .fixed_view_mut::<2, 3>(0, 3)
                .copy_from(&residual.by_point);
            let weighted = jacobian.transpose() * residual.weight * weight;
            sums.information += weighted * jacobian;
            sums.gradient += weighted * residual.error;
            sums.weight += weight;
            sums.squares += weight * squared;
        }
        sums
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn camera() -> CameraIntrinsics {
        CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)
    }

    fn truth() -> Pose {
        let turn = Rotation3::from_euler_angles(0.1, -0.2, 0.05).into_inner();
        Pose::new(turn, Vector3::new(0.3, -0.1, 0.4))
    }

    fn matches(rng: &mut StdRng, count: usize, noise: f64) -> Vec<Match> {
        let pose = truth();
        let mut gauss = || {
            let sum: f64 = (0..12).map(|_| rng.random::<f64>()).sum();
            noise * (sum - 6.0)
        };
        (0..count)
            .map(|i| {
                // A fixed scene: only the noise is random.
                let (a, b, c) = (i as f64 * 0.618, i as f64 * 0.382, i as f64 * 0.271);
                let object = Point3::new(
                    3.0 * a.fract() - 1.5,
                    2.4 * b.fract() - 1.2,
                    4.0 + 3.0 * c.fract(),
                );
                let place = camera().project(&Point3::from(
                    pose.rotation * object.coords + pose.translation,
                ));
                Match {
                    object,
                    image: Point2::new(place.x + gauss(), place.y + gauss()),
                    spread: Matrix3::zeros(),
                }
            })
            .collect()
    }

    fn off(found: &Pose) -> Vector3<f64> {
        found.inverse().translation - truth().inverse().translation
    }

    #[test]
    fn wrong_matches_do_not_move_an_exact_pose() {
        let mut all = matches(&mut StdRng::seed_from_u64(1), 40, 0.0);
        for m in all.iter_mut().step_by(4) {
            m.image.x += 30.0;
        }
        let mut start = truth();
        start.translation.x += 0.004;
        let found = refine(&start, &all, &camera(), 4.0).unwrap();
        assert!(off(&found.pose).norm() < 1e-9);
        assert!(found.position_std < 1e-9 && found.rotation_std_deg < 1e-9);
    }

    /// The camera centres from 400 noisy images scatter as much as each of them says.
    #[test]
    fn the_standard_deviation_is_that_of_the_error() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut scatter = Matrix3::zeros();
        let mut said = 0.0;
        const RUNS: usize = 400;
        for _ in 0..RUNS {
            let all = matches(&mut rng, 40, 1.0);
            let found = refine(&truth(), &all, &camera(), 4.0).unwrap();
            let off = off(&found.pose);
            scatter += off * off.transpose() / RUNS as f64;
            said += found.position_std / RUNS as f64;
        }
        let real = scatter.symmetric_eigenvalues().max().sqrt();
        assert!((said / real - 1.0).abs() < 0.15, "said {said}, real {real}");
    }

    #[test]
    fn matches_that_leave_the_pose_open_give_none() {
        let mut all = matches(&mut StdRng::seed_from_u64(1), 40, 0.0);
        assert!(refine(&truth(), &all[..3], &camera(), 4.0).is_none());
        all.iter_mut()
            .for_each(|m| *m = matches(&mut StdRng::seed_from_u64(1), 1, 0.0)[0]);
        assert!(refine(&truth(), &all, &camera(), 4.0).is_none());
        assert!(refine(&truth(), &[], &camera(), 4.0).is_none());
    }
}
