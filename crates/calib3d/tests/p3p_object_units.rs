//! P3P must not depend on the unit the object is measured in.
//!
//! The quartic's coefficients are sixth powers of a length and were compared
//! with an absolute 1e-14, so shrinking a scene lost its solutions: of the 200
//! exact problems below, 77 were solved with points spread over 6 mm (in
//! metres) and none over 2 mm, where `solve_pnp_ransac` then failed with
//! "RANSAC failed to estimate PnP pose". `cv2.solveP3P` 4.13 (both
//! `SOLVEPNP_P3P` and `SOLVEPNP_AP3P`) solves all 200 down to a scale of 1e-4.

use cv_calib3d::pnp::{PnpSolver, solve_pnp_ransac};
use cv_core::{CameraIntrinsics, Distortion, PinholeModel, Pose};
use nalgebra::{Point2, Point3, Rotation3, Vector3};

struct Lcg(u64);
impl Lcg {
    fn vector(&mut self) -> Vector3<f64> {
        Vector3::from_fn(|_, _| {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 30) as f64 - 1.0
        })
    }
}

fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics::new(800.0, 800.0, 320.0, 240.0, 640, 480)
}

/// A pose, `n` points in a cube of half side `scale` and their projections.
fn problem(rng: &mut Lcg, n: usize, scale: f64) -> (Pose, Vec<Point3<f64>>, Vec<Point2<f64>>) {
    let pose = Pose::new(
        Rotation3::new(rng.vector() * 0.6).into_inner(),
        Vector3::new(0.1, 0.0, 6.0) * scale,
    );
    let object: Vec<Point3<f64>> = (0..n).map(|_| (rng.vector() * scale).into()).collect();
    let image = object
        .iter()
        .map(|p| intrinsics().project(&Point3::from(pose.rotation * p.coords + pose.translation)))
        .collect();
    (pose, object, image)
}

#[test]
fn p3p_solves_every_scale() {
    let model = PinholeModel::new(intrinsics(), Distortion::none());
    for scale in [1e3, 1.0, 1e-2, 1e-3, 1e-4, 1e-6] {
        let mut rng = Lcg(3);
        let mut solved = 0;
        for _ in 0..200 {
            let (truth, o, i) = problem(&mut rng, 3, scale);
            let poses = PnpSolver::estimate_p3p(
                &[o[0].coords, o[1].coords, o[2].coords],
                &[[i[0].x, i[0].y], [i[1].x, i[1].y], [i[2].x, i[2].y]],
                &model,
            )
            .unwrap();
            if poses.iter().any(|p| {
                p.rotation.angle_to(&truth.rotation) < 1e-4
                    && (p.translation - truth.translation).norm() < 1e-3 * scale
            }) {
                solved += 1;
            }
        }
        // One problem of the 200 has a nearly fourfold root, where rounding
        // decides whether the candidate passes the solver's own check.
        assert!(solved >= 199, "scale {scale}: {solved} of 200 solved");
    }
}

#[test]
fn ransac_pnp_solves_a_millimetre_scene() {
    let mut rng = Lcg(5);
    let (truth, object, image) = problem(&mut rng, 30, 1e-3);
    let (pose, inliers) = solve_pnp_ransac(&object, &image, &intrinsics(), None, 2.0, 100).unwrap();
    assert!(inliers.iter().all(|&i| i));
    assert!(pose.rotation.angle_to(&truth.rotation) < 1e-6);
    assert!((pose.translation - truth.translation).norm() < 1e-9);
}
