#![forbid(unsafe_code)]
//! Undistortion against OpenCV 5, triangulation against COLMAP (pycolmap 4.2.1)
//! and pose refinement against SciPy, on hard cases.
//! `fixtures/multiview_reference.py` prints the values.

use cv_calib3d::{
    solve_pnp_ransac, solve_pnp_refine, triangulate_points, undistort_features, undistort_points,
};
use cv_core::{CameraIntrinsics, Descriptor, Descriptors, Distortion, KeyPoint, Pose};
use nalgebra::{Matrix3x4, Point2, Point3, Quaternion, UnitQuaternion, Vector3};

const FR1: [f64; 5] = [0.2624, -0.9531, -0.0054, 0.0026, 1.1633];

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(517.3, 516.5, 318.6, 255.3, 640, 480)
}

fn lens([k1, k2, p1, p2, k3]: [f64; 5]) -> Distortion {
    Distortion::new(k1, k2, p1, p2, k3)
}

/// `cv2.undistortPoints` with 2000 iterations, at the corners and borders of
/// the image.
#[test]
fn features_are_undistorted_as_by_opencv() {
    let pixels = [
        (0.0, 0.0),
        (639.0, 0.0),
        (0.0, 479.0),
        (639.0, 479.0),
        (318.0, 10.0),
        (12.0, 250.0),
        (500.0, 400.0),
    ];
    let cases = [
        (
            FR1,
            [
                (15.701394304, 14.635555881),
                (620.408558042, 15.714822119),
                (10.714831016, 472.421153004),
                (625.31842778, 471.33087166),
                (317.739595304, 17.451597832),
                (18.092891535, 251.034336728),
                (495.786673983, 397.368106107),
            ],
        ),
        (
            [-0.45, 0.25, 0.002, -0.003, -0.05],
            [
                (-109.221315594, -91.005470057),
                (762.959343815, -98.434063936),
                (-98.661959487, 548.346438522),
                (751.519342426, 554.611341122),
                (318.4251852, -21.191138729),
                (-47.594602573, 248.333653814),
                (520.14979588, 415.448901538),
            ],
        ),
        (
            [0.4, 0.2, 0.001, 0.001, 0.1],
            [
                (55.560742559, 44.486067511),
                (582.244502777, 44.898185164),
                (52.028083732, 442.177668127),
                (585.781526496, 441.791934025),
                (317.954852798, 28.926812167),
                (46.453380936, 250.470901028),
                (486.932844364, 389.559804585),
            ],
        ),
    ];
    for (coefficients, expected) in cases {
        let lens = lens(coefficients);
        let mut features = Descriptors {
            descriptors: pixels
                .iter()
                .map(|&(x, y)| Descriptor::new(vec![0; 32], KeyPoint::new(x, y)))
                .collect(),
        };
        let kept = undistort_features(&mut features, &camera(), &lens).unwrap();
        assert_eq!(kept.len(), pixels.len());
        let points: Vec<_> = pixels.iter().map(|&(x, y)| Point2::new(x, y)).collect();
        let points = undistort_points(&points, &camera(), &lens).unwrap();
        for ((feature, point), (x, y)) in features.descriptors.iter().zip(points).zip(expected) {
            let at = Point2::new(feature.keypoint.x, feature.keypoint.y);
            assert!(
                (at - Point2::new(x, y)).norm() < 1e-7,
                "{at} against {x}, {y}"
            );
            assert!((at - point).norm() < 1e-9);
        }
    }
}

/// `pycolmap.triangulate_point`: a baseline of 6 mrad, a point at 0.35 with 0.7
/// px of noise, a forward motion, and a point behind both cameras. The last one
/// has to come out behind them: the caller's test of the depth needs that.
#[test]
fn points_are_triangulated_as_by_colmap() {
    let cases = [
        (
            [-0.03, 0.0, 0.002],
            [0.4, -0.3, 5.0],
            [-3.0270383134955967, 1.8127427596316887, 4.911325118315374],
        ),
        (
            [-0.1, 0.02, 0.0],
            [0.05, 0.04, 0.35],
            [-1.1504838429732338, 1.7791026705046673, -0.7727665763641882],
        ),
        (
            [0.0, 0.01, -0.4],
            [0.5, 0.3, 2.0],
            [-1.4562181764421602, 2.242215258956401, 0.9462835902507144],
        ),
        (
            [-0.3, 0.0, 0.0],
            [0.2, 0.1, -2.0],
            [-0.0896243038555015, 1.7365902530548645, -2.888378383860915],
        ),
    ];
    let first = Pose::from_quat_translation(
        UnitQuaternion::from_scaled_axis(Vector3::new(0.1, 0.4, -0.2)),
        Vector3::new(1.0, -2.0, 0.5),
    );
    let r = UnitQuaternion::from_scaled_axis(Vector3::new(0.02, -0.05, 0.01));
    let matrix = |p: &Pose| -> Matrix3x4<f64> { p.matrix().fixed_view::<3, 4>(0, 0).into_owned() };
    for (i, (b, x, expected)) in cases.into_iter().enumerate() {
        let (b, x) = (Vector3::from(b), Vector3::from(x));
        let second = Pose::from_quat_translation(r * first.rotation, r * first.translation + b);
        let y = r * x + b;
        let n: [f64; 4] = std::array::from_fn(|k| 0.7 / 517.0 * (1.1 * i as f64 + k as f64).sin());
        let a = Point2::new(x.x / x.z + n[0], x.y / x.z + n[1]);
        let c = Point2::new(y.x / y.z + n[2], y.y / y.z + n[3]);
        let found = triangulate_points(&matrix(&first), &matrix(&second), &[a], &[c]).unwrap()[0];
        assert!(
            (found - Point3::from(expected)).norm() < 1e-8,
            "case {i}: {found}"
        );
        let behind = first.transform_point(&found).z < 0.0;
        assert_eq!(behind, x.z < 0.0, "case {i}");
    }
}

/// World points, pixels, the pose before the noise and the lens.
type Resection = (Vec<Point3<f64>>, Vec<Point2<f64>>, Pose, Option<Distortion>);

/// The scenes of `multiview_reference.py`.
fn resection(name: &str) -> Resection {
    let k = camera();
    let truth = Pose::from_quat_translation(
        UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -0.9, 0.3)),
        Vector3::new(0.3, -0.5, 0.8),
    );
    let lens = (name == "lens").then(|| lens(FR1));
    let (points, pixels) = (0..30)
        .map(|i| {
            let i = f64::from(i);
            let ray = Vector3::new(0.55 * (1.7 * i).sin(), 0.42 * (2.9 * i).cos(), 1.0);
            let wave = (4.1 * i).sin();
            let depth = match name {
                "wall" => 2.5,
                "near" => 0.55 + 0.25 * wave,
                "far" => 9.0 + wave,
                _ => 3.0 + 2.0 * wave,
            };
            let (u, v) = lens.map_or((ray.x, ray.y), |l| l.apply(ray.x, ray.y));
            (
                truth.inverse().transform_point(&Point3::from(ray * depth)),
                Point2::new(
                    u * k.fx + k.cx + (12.9 * i + 1.0).sin(),
                    v * k.fy + k.cy + (78.2 * i + 2.0).sin(),
                ),
            )
        })
        .unzip();
    (points, pixels, truth, lens)
}

/// The minimum according to `scipy.optimize.least_squares`, for a wall, points at
/// 0.3 to 0.8, points at 10, and a lens. `pycolmap.refine_absolute_pose` stops
/// within 1e-5 of it.
#[test]
fn a_pose_is_refined_to_the_least_squares_minimum() {
    for (name, q, t) in [
        (
            "wall",
            [
                0.190684231309,
                -0.430171315594,
                0.143648595221,
                0.870607399613,
            ],
            [0.299697161612, -0.502511362505, 0.798283656885],
        ),
        (
            "near",
            [
                0.191204245034,
                -0.430361590364,
                0.14340575377,
                0.870439330457,
            ],
            [0.300013059818, -0.499986128637, 0.799800343178],
        ),
        (
            "far",
            [
                0.190973253345,
                -0.43026477028,
                0.143515476957,
                0.870519817027,
            ],
            [0.299449488332, -0.505433330165, 0.79333859249],
        ),
        (
            "lens",
            [
                0.191211545618,
                -0.430384918121,
                0.143401608892,
                0.870426875529,
            ],
            [0.300197164543, -0.500055761457, 0.799484633358],
        ),
    ] {
        let (points, pixels, truth, lens) = resection(name);
        let start = Pose::from_quat_translation(
            UnitQuaternion::from_scaled_axis(truth.rotation.scaled_axis().add_scalar(0.03)),
            truth.translation.add_scalar(0.05),
        );
        let k = camera();
        let found = solve_pnp_refine(&start, &points, &pixels, &k, lens.as_ref(), 50).unwrap();
        let expected = UnitQuaternion::from_quaternion(Quaternion::new(q[3], q[0], q[1], q[2]));
        let turn = found.rotation.angle_to(&expected);
        let shift = (found.translation - Vector3::from(t)).norm();
        assert!(
            turn < 1e-6 && shift < 1e-6,
            "{name}: {turn:.1e} {shift:.1e}"
        );
    }
}

/// The pose of `solve_pnp_ransac` is the least-squares fit to its inliers, as
/// in OpenCV and COLMAP. The pose of the best three points fits those three
/// exactly, so with few inliers its mean error can be the smaller one while its
/// squared error, and its distance from the truth, are larger.
#[test]
fn a_few_inliers_get_a_least_squares_pose() {
    let k = camera();
    for turn in 0..20 {
        let (mut points, mut pixels, _, _) = resection("general");
        points.rotate_left(turn);
        pixels.rotate_left(turn);
        points.truncate(9);
        pixels.truncate(9);
        let (pose, inliers) = solve_pnp_ransac(&points, &pixels, &k, None, 4.0, 200).unwrap();
        let of = |keep: &[bool]| -> (Vec<_>, Vec<_>) {
            let all = points.iter().zip(&pixels).zip(keep);
            all.filter(|(_, k)| **k).map(|((p, u), _)| (*p, *u)).unzip()
        };
        let (points, pixels) = of(&inliers);
        assert!(points.len() >= 6, "{turn}: {}", points.len());
        let best = solve_pnp_refine(&pose, &points, &pixels, &k, None, 50).unwrap();
        let shift = (best.translation - pose.translation).norm();
        assert!(shift < 1e-6, "{turn}: {shift:.1e} from the best pose");
    }
}
