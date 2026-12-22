//! EPnP on measurements with noise, against OpenCV.
//!
//! `estimate_epnp` treated a smallest singular value above `1e-8` of the
//! largest as degenerate. That value is zero only for exact projections, so
//! every real input was refused: 0 of 100 problems with 0.5 px of noise
//! returned a pose. The single null-space vector it then used is also only the
//! exact-data solution; on noisy minimal samples it was up to 2.8 rad off.

use cv_calib3d::pnp::PnpSolver;
use cv_core::{CameraIntrinsics, Distortion, PinholeModel, Pose};
use nalgebra::{Matrix3, Rotation3, Vector3};

fn camera() -> PinholeModel {
    PinholeModel::new(
        CameraIntrinsics::new(800.0, 790.0, 320.0, 240.0, 640, 480),
        Distortion::none(),
    )
}

fn angle_between(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (((a.transpose() * b).trace() - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
}

const OBJECT: [[f64; 3]; 8] = [
    [0.61, 0.616, 0.031],
    [-0.428, -0.892, -0.233],
    [-0.183, -0.909, -0.902],
    [0.998, 0.305, -0.531],
    [-0.13, 0.948, 0.795],
    [0.688, -0.215, -0.014],
    [0.353, -0.878, 0.111],
    [-0.457, 0.759, -0.872],
];
/// Projections with 0.5 px of Gaussian noise.
const IMAGE: [[f64; 2]; 8] = [
    [375.87, 293.76],
    [329.09, 91.95],
    [412.72, 116.02],
    [464.61, 288.46],
    [248.65, 287.48],
    [415.45, 199.83],
    [396.38, 106.6],
    [303.75, 352.37],
];

/// `cv2.solvePnP(..., flags=cv2.SOLVEPNP_EPNP)` 4.13 on the same points.
#[test]
fn noisy_points_give_the_pose_opencv_gives() {
    let cases = [
        (
            8,
            Matrix3::new(
                0.8600763759877529,
                -0.2588576899903946,
                -0.439614972220704,
                0.11402358556561445,
                0.9374496731357043,
                -0.32891751591017787,
                0.4972597403797482,
                0.23276770968198718,
                0.8357941995053971,
            ),
            Vector3::new(
                0.09705953845000398,
                -0.20071024071292615,
                5.9924884045534546,
            ),
            0.4852927365226214,
        ),
        (
            6,
            Matrix3::new(
                0.8608455011774226,
                -0.2604968675410394,
                -0.4371343101426588,
                0.11735532485432915,
                0.9375092634379906,
                -0.3275730585629581,
                0.49514922077180623,
                0.2306897547990861,
                0.8376213262565673,
            ),
            Vector3::new(0.09787540434598879, -0.20105774566979132, 6.012270327056441),
            0.40732088107109715,
        ),
    ];
    let object: Vec<Vector3<f64>> = OBJECT.iter().map(|p| Vector3::from(*p)).collect();
    for (n, r_cv, t_cv, rms_cv) in cases {
        let pose = PnpSolver::estimate_epnp(&object[..n], &IMAGE[..n], &camera()).unwrap();
        let (r, t) = (
            angle_between(&pose.rotation_matrix(), &r_cv),
            (pose.translation - t_cv).norm(),
        );
        let squared: f64 = object[..n]
            .iter()
            .zip(&IMAGE)
            .map(|(p, q)| {
                let c = pose.rotation * p + pose.translation;
                (800.0 * c.x / c.z + 320.0 - q[0]).powi(2)
                    + (790.0 * c.y / c.z + 240.0 - q[1]).powi(2)
            })
            .sum();
        let rms = (squared / n as f64).sqrt();
        // At n = 6 the two agree to 2e-6 rad. At n = 8 they settle on
        // different beta candidates, 0.002 rad apart, and this one fits the
        // measurements better (0.464 px against 0.485 px).
        assert!(r < 5e-3 && t < 5e-2, "n = {n}: {r} rad, {t} from OpenCV");
        assert!(rms < rms_cv + 1e-3, "n = {n}: {rms} px, OpenCV {rms_cv} px");
    }
}

/// 0.5 px of noise on 6 to 100 points: OpenCV's worst rotation error over 100
/// such problems is 0.034 rad at n = 6 and 0.0018 rad at n = 100.
#[test]
fn noise_degrades_the_pose_gracefully() {
    let mut state = 3u64;
    let mut unit = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f64 / (1u64 << 31) as f64
    };
    for (n, limit) in [(6usize, 0.08), (10, 0.03), (30, 0.012), (100, 0.006)] {
        for case in 0..100 {
            let mut vector = || Vector3::from_fn(|_, _| 2.0 * unit() - 1.0);
            let truth = Pose::new(
                Rotation3::new(vector() * 0.6).into_inner(),
                Vector3::new(0.1, 0.0, 6.0),
            );
            let object: Vec<Vector3<f64>> = (0..n).map(|_| vector()).collect();
            let image: Vec<[f64; 2]> = object
                .iter()
                .map(|p| {
                    let c = truth.rotation * p + truth.translation;
                    // Uniform with a standard deviation of 0.5 px.
                    let mut noise = || (unit() - 0.5) * 3f64.sqrt();
                    [
                        800.0 * c.x / c.z + 320.0 + noise(),
                        790.0 * c.y / c.z + 240.0 + noise(),
                    ]
                })
                .collect();
            let pose = PnpSolver::estimate_epnp(&object, &image, &camera())
                .unwrap_or_else(|e| panic!("n = {n}, case {case}: {e}"));
            let err = angle_between(&pose.rotation_matrix(), &truth.rotation_matrix());
            assert!(err < limit, "n = {n}, case {case}: {err} rad");
        }
    }
}

/// Coplanar points leave the fourth control point undefined; they are solved
/// through the homography of their plane.
#[test]
fn coplanar_points_are_solved() {
    let object: Vec<Vector3<f64>> = OBJECT
        .iter()
        .map(|p| Vector3::new(p[0], p[1], 0.3 * p[0] - 0.2 * p[1]))
        .collect();
    let truth = Pose::new(
        Rotation3::from_euler_angles(0.3, -0.5, 0.2).into_inner(),
        Vector3::new(0.1, -0.2, 6.0),
    );
    for noise in [0.0, 0.3] {
        let image: Vec<[f64; 2]> = object
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let c = truth.rotation * p + truth.translation;
                let s = if i % 3 == 0 { noise } else { -noise };
                [800.0 * c.x / c.z + 320.0 + s, 790.0 * c.y / c.z + 240.0 - s]
            })
            .collect();
        let pose = PnpSolver::estimate_epnp(&object, &image, &camera()).unwrap();
        let err = angle_between(&pose.rotation_matrix(), &truth.rotation_matrix());
        assert!(err < 1e-7 + 0.1 * noise, "noise {noise}: {err} rad");
    }
}
