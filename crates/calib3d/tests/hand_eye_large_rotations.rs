//! Hand-eye calibration with large rotations between views.
//!
//! The rotation solve works on quaternions, and `q` and `-q` are the same
//! rotation. For a relative motion of more than 120 degrees the matrix to
//! quaternion conversion picks a sign from the dominant axis, which differs
//! between the gripper motion and the camera motion, so the pair entered the
//! system as `qA qX = -qX qB` and pulled the answer to an unrelated rotation:
//! with flange orientations spread over +-3.1 rad, 50 of 200 noise-free
//! problems came back wrong, by up to pi, as `Some`. `cv2.calibrateHandEye`
//! 4.13 (Park) recovers all 200 of the same problems to below 1e-6 rad.

use cv_calib3d::{
    HandEyeMethod, RobotWorldHandEyeMethod, calibrate_hand_eye, calibrate_robot_world_hand_eye,
};
use nalgebra::{Matrix3, Rotation3, Unit, Vector3};

struct Lcg(u64);
impl Lcg {
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
    fn signed(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
    fn vector(&mut self) -> Vector3<f64> {
        Vector3::new(self.signed(), self.signed(), self.signed())
    }
    fn rotation(&mut self, max_angle: f64) -> Matrix3<f64> {
        let axis = Unit::new_normalize(self.vector());
        let angle = self.signed() * max_angle;
        Rotation3::from_axis_angle(&axis, angle).into_inner()
    }
}

fn angle_between(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (((a.transpose() * b).trace() - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
}

/// Worst rotation and translation error over 200 random problems whose
/// orientations span +-`spread` rad, with `noise` rad added to every measured
/// target rotation.
fn worst_hand_eye_error(spread: f64, noise: f64) -> (f64, f64) {
    let mut rng = Lcg(1);
    let (mut worst_r, mut worst_t) = (0.0f64, 0.0f64);
    for _ in 0..200 {
        let (x_r, x_t) = (rng.rotation(3.0), rng.vector() * 0.1);
        let (b_r, b_t) = (rng.rotation(3.0), rng.vector());
        let (mut r_g, mut t_g, mut r_c, mut t_c) = (vec![], vec![], vec![], vec![]);
        for _ in 0..10 {
            let (g_r, g_t) = (rng.rotation(spread), rng.vector());
            // G X T = H, with H the fixed target pose: T = (G X)^-1 H.
            let gx_inv = (g_r * x_r).transpose();
            r_g.push(g_r);
            t_g.push(g_t);
            r_c.push(rng.rotation(noise) * gx_inv * b_r);
            t_c.push(gx_inv * (b_t - (g_r * x_t + g_t)));
        }
        let (r, t) = calibrate_hand_eye(&r_g, &t_g, &r_c, &t_c, HandEyeMethod::Park).unwrap();
        worst_r = worst_r.max(angle_between(&r, &x_r));
        worst_t = worst_t.max((t - x_t).norm());
    }
    (worst_r, worst_t)
}

#[test]
fn hand_eye_is_exact_whatever_the_rotation_between_views() {
    for spread in [1.0, 2.2, 3.1] {
        let (r, t) = worst_hand_eye_error(spread, 0.0);
        assert!(
            r < 1e-6 && t < 1e-6,
            "spread {spread}: worst error {r} rad, {t} m"
        );
    }
}

/// Near half a turn the scalar part is near zero and noise decides its sign,
/// so choosing `w >= 0` alone is not enough.
#[test]
fn hand_eye_tolerates_noise_near_half_a_turn() {
    let (r, t) = worst_hand_eye_error(3.1, 5e-3);
    assert!(r < 0.02 && t < 0.05, "worst error {r} rad, {t} m");
}

/// `calibrate_robot_world_hand_eye` stays exact there too.
#[test]
fn robot_world_is_exact_with_large_rotations() {
    let mut rng = Lcg(7);
    for case in 0..200 {
        let (x_r, x_t) = (rng.rotation(3.0), rng.vector());
        let (z_r, z_t) = (rng.rotation(3.0), rng.vector() * 0.1);
        let (mut r_a, mut t_a, mut r_b, mut t_b) = (vec![], vec![], vec![], vec![]);
        for _ in 0..10 {
            let (b_r, b_t) = (rng.rotation(3.1), rng.vector());
            // A X = Z B, so A = Z B X^-1.
            let a_r = z_r * b_r * x_r.transpose();
            r_a.push(a_r);
            t_a.push(z_r * b_t + z_t - a_r * x_t);
            r_b.push(b_r);
            t_b.push(b_t);
        }
        let (rx, tx, rz, tz) =
            calibrate_robot_world_hand_eye(&r_a, &t_a, &r_b, &t_b, RobotWorldHandEyeMethod::Shah)
                .unwrap();
        let err = angle_between(&rx, &x_r)
            .max(angle_between(&rz, &z_r))
            .max((tx - x_t).norm())
            .max((tz - z_t).norm());
        assert!(err < 1e-6, "case {case}: error {err}");
    }
}

/// Tsai's method leaves out motions of more than 116 degrees. Here only turns
/// about one axis remain, which leave the camera open, and it returned `None`
/// where the other methods solve the problem.
#[test]
fn tsai_uses_all_motions_when_the_medium_ones_turn_about_one_axis() {
    let degrees = |x: f64, y: f64, z: f64| {
        Rotation3::new(Vector3::new(x, y, z).map(f64::to_radians)).into_inner()
    };
    let (x_r, x_t) = (degrees(20.0, -30.0, 10.0), Vector3::new(0.05, -0.02, 0.1));
    let (b_r, b_t) = (degrees(5.0, 10.0, 40.0), Vector3::new(0.5, 0.1, 0.8));
    let turns = [
        degrees(0.0, 0.0, 0.0),
        degrees(0.0, 0.0, 40.0),
        degrees(0.0, 0.0, 80.0),
        degrees(170.0, 0.0, 0.0),
    ];
    // With noise, the turns about one axis no longer have rank two exactly.
    for (noise, limit) in [(0.0, 1e-9), (0.1_f64.to_radians(), 0.01)] {
        let mut rng = Lcg(3);
        let (mut r_g, mut t_g, mut r_c, mut t_c) = (vec![], vec![], vec![], vec![]);
        for (i, g_r) in turns.iter().enumerate() {
            let i = i as f64;
            let g_t = Vector3::new(0.1 * i, 0.05 * i * i, 0.2 - 0.03 * i);
            let gx_inv = (g_r * x_r).transpose();
            r_g.push(rng.rotation(noise) * g_r);
            t_g.push(g_t);
            r_c.push(rng.rotation(noise) * gx_inv * b_r);
            t_c.push(gx_inv * (b_t - (g_r * x_t + g_t)));
        }
        let (r, t) = calibrate_hand_eye(&r_g, &t_g, &r_c, &t_c, HandEyeMethod::Tsai)
            .unwrap_or_else(|| panic!("no answer with noise {noise}"));
        let error = (r - x_r).norm().max((t - x_t).norm());
        assert!(error < limit, "noise {noise}: error {error}");
    }
}
