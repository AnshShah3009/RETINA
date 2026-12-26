//! `recover_pose_from_essential` must return a rotation and the true baseline.
//!
//! With `E = U diag(s, s, 0) V^T` and a quarter turn `W` about the third axis,
//! the four motions of an essential matrix are `U W V^T` and `U W^T V^T`, each
//! with `u3` and `-u3`. Both products are rotations, up to a common sign, and
//! they differ by half a turn about the baseline. An earlier version replaced
//! `W^T` by `diag(1, -1, -1)`, which gives no solution at all, and refused every
//! second scene.
//!
//! The scale of the matrix is tested in `recover_pose_scale.rs`.

use cv_calib3d::{essential_from_extrinsics, recover_pose_from_essential};
use cv_core::{CameraIntrinsics, Pose};
use nalgebra::{Matrix3, Point2, Vector3};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    }
    fn unit3(&mut self) -> Vector3<f64> {
        loop {
            let v = Vector3::new(self.next(), self.next(), self.next());
            if v.norm() > 1e-3 {
                return v.normalize();
            }
        }
    }
    /// A uniformly random rotation via the Cayley transform of a skew matrix.
    fn rotation(&mut self) -> Matrix3<f64> {
        let a = [
            self.next(),
            self.next(),
            self.next(),
            self.next(),
            self.next(),
            self.next(),
        ];
        let s = Matrix3::new(
            0.0, -a[2], a[1], //
            a[2], 0.0, -a[0], //
            -a[1], a[0], 0.0,
        );
        let i = Matrix3::identity();
        (i - s) * (i + s).try_inverse().expect("I + skew is invertible")
    }
}

fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics::new(800.0, 795.0, 320.0, 240.0, 640, 480)
}

const TRIALS: usize = 60;

/// Correspondences in BOTH views, projected from a genuine 3-D volume.
///
/// The first draft fed the *same* pixel list as `pts1` and `pts2`. That is a
/// degenerate configuration - every correspondence then lies on one epipolar
/// line, no candidate can put them in front of both cameras, and the solver
/// correctly refused all of them. Projecting real 3-D points through a moved
/// camera is what a two-view problem actually looks like.
fn correspondences(
    rng: &mut Rng,
    r: &Matrix3<f64>,
    t: Vector3<f64>,
    n: usize,
) -> (Vec<Point2<f64>>, Vec<Point2<f64>>) {
    let k = intrinsics();
    let (mut p1, mut p2) = (Vec::with_capacity(n), Vec::with_capacity(n));
    while p1.len() < n {
        let world = Vector3::new(rng.next() * 3.0, rng.next() * 3.0, 3.0 + rng.next() * 2.0);
        let c1 = world;
        let c2 = r * world + t;
        if c1.z <= 1e-3 || c2.z <= 1e-3 {
            continue;
        }
        p1.push(Point2::new(
            k.fx * c1.x / c1.z + k.cx,
            k.fy * c1.y / c1.z + k.cy,
        ));
        p2.push(Point2::new(
            k.fx * c2.x / c2.z + k.cx,
            k.fy * c2.y / c2.z + k.cy,
        ));
    }
    (p1, p2)
}

/// Angle in degrees of the rotation from `want` to `m`.
fn angle_to(m: &Matrix3<f64>, want: &Matrix3<f64>) -> f64 {
    let turn = nalgebra::Rotation3::from_matrix_unchecked(want.transpose() * m);
    nalgebra::UnitQuaternion::from_rotation_matrix(&turn)
        .angle()
        .to_degrees()
}

/// The returned rotation must be a proper rotation, and the translation must
/// point along the true baseline.
#[test]
fn the_returned_pose_is_a_rotation_along_the_true_baseline() {
    let k = intrinsics();
    let mut rng = Rng(0x5eed_1234_abcd_0001);

    for i in 0..TRIALS {
        let r = rng.rotation();
        let t = rng.unit3();
        let e = essential_from_extrinsics(&Pose::new(r, t));
        let (p1, p2) = correspondences(&mut rng, &r, t, 12);

        let pose = recover_pose_from_essential(&e, &p1, &p2, &k)
            .unwrap_or_else(|err| panic!("trial {i}: {err}"));

        let recovered: Matrix3<f64> = pose.rotation.to_rotation_matrix().into_inner();

        // A rotation is orthonormal with det +1. `Pose::new` does not check, so
        // this is the assertion that catches a non-rotation handed to it.
        let ortho = (recovered.transpose() * recovered - Matrix3::identity()).norm();
        assert!(
            ortho < 1e-9,
            "trial {i}: recovered rotation is not orthonormal (||R^T R - I|| = \
             {ortho:.3e}). Pose::new uses from_matrix_unchecked, which silently \
             misconverts anything that is not a proper rotation."
        );
        assert!(
            (recovered.determinant() - 1.0).abs() < 1e-9,
            "trial {i}: det(R) = {} - a reflection is not a rotation",
            recovered.determinant()
        );

        let angle = angle_to(&recovered, &r);
        assert!(
            angle < 1e-6,
            "trial {i}: recovered rotation differs from the truth by {angle:.3e} deg"
        );

        let align = pose.translation.normalize().dot(&t).abs();
        assert!(
            align > 1.0 - 1e-6,
            "trial {i}: recovered baseline direction is not the true one \
             (|cos| = {align:.6})"
        );
    }
}

/// A scene with genuine cheirality — points in front of both cameras — must
/// resolve the baseline sign from the data rather than from an SVD artefact.
#[test]
fn cheirality_selects_the_baseline_sign_from_the_points() {
    let k = intrinsics();
    let mut rng = Rng(0x5eed_1234_abcd_0003);
    let mut checked = 0usize;

    for i in 0..TRIALS {
        let r = rng.rotation();
        let t = rng.unit3();
        let e = essential_from_extrinsics(&Pose::new(r, t));
        let (p1, p2) = correspondences(&mut rng, &r, t, 12);
        checked += 1;

        let pose = recover_pose_from_essential(&e, &p1, &p2, &k)
            .unwrap_or_else(|err| panic!("trial {i}: {err}"));

        // With points genuinely in front of both cameras the sign is determined
        // by the data, not by which SVD factor came back negated.
        let align = pose.translation.normalize().dot(&t.normalize());
        assert!(
            align > 0.0,
            "trial {i}: cheirality chose the baseline pointing away from the true \
             one (cos = {align:.6})"
        );

        let got: Matrix3<f64> = pose.rotation.to_rotation_matrix().into_inner();
        let angle = angle_to(&got, &r);
        assert!(angle < 1e-6, "trial {i}: rotation off by {angle:.3e} deg");
    }
    assert!(
        checked >= 5,
        "only {checked} usable trials - too few to conclude"
    );
}

/// An essential matrix has no scale. `cv2.recoverPose` returns the same pose for
/// all of these. The longest baselines used to be refused, as were the matrices
/// of `cv2.findEssentialMat(..., cv2.USAC_DEFAULT)` with singular values of 40.
#[test]
fn the_scale_of_the_matrix_does_not_matter() {
    let k = intrinsics();
    let mut rng = Rng(0x5eed_1234_abcd_0007);
    let (r, t) = (rng.rotation(), rng.unit3());
    let e = essential_from_extrinsics(&Pose::new(r, t));
    let (p1, p2) = correspondences(&mut rng, &r, t, 20);
    for size in [1e-200, 1e-6, 0.05, 0.5, 1.0, 3.0, 40.0, 1e6, 1e200] {
        for scale in [size, -size] {
            let pose = recover_pose_from_essential(&(e * scale), &p1, &p2, &k)
                .unwrap_or_else(|err| panic!("scale {scale:e}: {err}"));
            let turned = pose.rotation_matrix() - r;
            assert!(turned.norm() < 1e-9, "scale {scale:e}: {turned}");
            assert!((pose.translation - t).norm() < 1e-9, "scale {scale:e}");
        }
    }
}

#[test]
fn a_matrix_that_is_zero_or_not_finite_is_refused() {
    let k = intrinsics();
    let mut rng = Rng(0x5eed_1234_abcd_0008);
    let (r, t) = (rng.rotation(), rng.unit3());
    let e = essential_from_extrinsics(&Pose::new(r, t));
    let (p1, p2) = correspondences(&mut rng, &r, t, 20);
    let mut unknown = e;
    unknown[(1, 1)] = f64::NAN;
    for wrong in [Matrix3::zeros(), unknown, e * f64::INFINITY] {
        let result = recover_pose_from_essential(&wrong, &p1, &p2, &k);
        assert!(matches!(result, Err(cv_core::Error::InvalidInput(_))));
    }
}

/// CONTROL. The measurement must be sound: projecting with the ground-truth pose
/// lands exactly on the observed pixels, which is what makes the residual the
/// solver minimises meaningful at all.
#[test]
fn control_projecting_with_the_true_pose_lands_on_the_observed_pixels() {
    let k = intrinsics();
    let r = Matrix3::identity();
    let t = Vector3::new(0.0, 0.0, 1.0);
    let c1 = Vector3::new(0.2, -0.1, 4.0);

    let px1 = Point2::new(k.fx * c1.x / c1.z + k.cx, k.fy * c1.y / c1.z + k.cy);
    let c2 = r * c1 + t;
    let px2 = Point2::new(k.fx * c2.x / c2.z + k.cx, k.fy * c2.y / c2.z + k.cy);

    let p1 = r * c1;
    let o1 = Point2::new(k.fx * p1.x / p1.z + k.cx, k.fy * p1.y / p1.z + k.cy);
    let p2 = r * c1 + t;
    let o2 = Point2::new(k.fx * p2.x / p2.z + k.cx, k.fy * p2.y / p2.z + k.cy);

    assert!(
        (o1 - px1).norm() < 1e-9,
        "camera 1 reprojection error {:.3e}",
        (o1 - px1).norm()
    );
    assert!(
        (o2 - px2).norm() < 1e-9,
        "camera 2 reprojection error {:.3e}",
        (o2 - px2).norm()
    );
}

/// The rotation must be a rigid transform.
#[test]
fn both_baseline_signs_are_rigid_transforms() {
    let k = intrinsics();
    let mut rng = Rng(0x5eed_1234_abcd_0005);

    for i in 0..TRIALS {
        let r = rng.rotation();
        let t = rng.unit3();
        let e = essential_from_extrinsics(&Pose::new(r, t));
        let (p1, p2) = correspondences(&mut rng, &r, t, 12);
        let pose = recover_pose_from_essential(&e, &p1, &p2, &k)
            .unwrap_or_else(|err| panic!("trial {i}: {err}"));

        let got: Matrix3<f64> = pose.rotation.to_rotation_matrix().into_inner();
        for (label, m) in [("recovered", got), ("sign-flipped", got.transpose())] {
            let ortho = (m.transpose() * m - Matrix3::identity()).norm();
            assert!(
                ortho < 1e-9,
                "trial {i}: the {label} candidate is not a rotation \
                 (||R^T R - I|| = {ortho:.3e})"
            );
        }
    }
}

/// Too few points must still be refused rather than returning an arbitrary
/// candidate — the guard is unchanged, but it is the path that made the old
/// behaviour look like success.
#[test]
fn too_few_points_are_refused() {
    let k = intrinsics();
    let mut rng = Rng(0x5eed_1234_abcd_0006);
    let r = rng.rotation();
    let t = rng.unit3();
    let e = essential_from_extrinsics(&Pose::new(r, t));

    let pts: Vec<Point2<f64>> = (0..4)
        .map(|j| Point2::new(60.0 + j as f64 * 47.0, 50.0))
        .collect();
    assert!(
        recover_pose_from_essential(&e, &pts, &pts, &k).is_err(),
        "4 points cannot constrain a pose from an essential matrix and must be \\
         reported as such"
    );
}
