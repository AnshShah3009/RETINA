//! Projection, its Jacobian, undistortion and the undistortion map of every
//! lens model against cv2 5.1.0. `fixtures/lens_models_cv2.py` made the values.

use cv_calib3d::{
    ProjectPointsOptions, init_undistort_rectify_map, project_points_with_distortion,
    project_points_with_jacobian, solve_pnp_lens, solve_pnp_ransac_lens, solve_pnp_refine_lens,
    undistort_points,
};
use cv_core::{
    CameraIntrinsics, Distortion, ExtendedDistortion, FisheyeDistortion, LensModel, Pose,
};
use nalgebra::{DMatrix, Point2, Point3, Rotation3, Vector3};

const REFERENCE: &str = include_str!("fixtures/lens_models_cv2.txt");
const RATIONAL_PRISM_TILT: [f64; 14] = [
    0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, -1e-3, -3e-3, 5e-4, 0.03, -0.05,
];

fn reference(name: &str) -> Vec<f64> {
    let line = REFERENCE
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no record {name}"));
    line.split(' ').map(|v| v.parse().unwrap()).collect()
}

fn points(values: &[f64]) -> Vec<Point2<f64>> {
    values
        .chunks_exact(2)
        .map(|p| Point2::new(p[0], p[1]))
        .collect()
}

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(600.0, 590.0, 330.0, 235.0, 640, 480)
}

fn pose() -> Pose {
    Pose::new(
        Rotation3::from_scaled_axis(Vector3::new(0.3, -0.2, 0.15)).into_inner(),
        Vector3::new(0.1, -0.2, 3.0),
    )
}

fn object() -> Vec<Point3<f64>> {
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.5, 0.2],
        [-1.2, 0.8, -0.3],
        [0.7, -1.1, 0.5],
        [-0.9, -0.6, 0.1],
    ]
    .map(Point3::from)
    .to_vec()
}

/// Largest distance between corresponding points.
fn distance(a: &[Point2<f64>], b: &[Point2<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
}

/// `columns` gives, for each column of RETINA's Jacobian (rotation,
/// translation, fx, fy, cx, cy, lens), the column of cv2's.
fn check_projection<L: LensModel>(name: &str, lens: &L, width: usize, columns: &[usize]) {
    let k = camera();
    let expected = points(&reference(&format!("{name}.pixels")));
    let result = project_points_with_jacobian(
        &object(),
        &k,
        &pose(),
        lens,
        ProjectPointsOptions {
            compute_jacobians: true,
        },
    )
    .unwrap();
    assert!(distance(&result.image_points, &expected) < 1e-10, "{name}");
    let plain = project_points_with_distortion(&object(), &k, &pose(), lens).unwrap();
    assert!(distance(&plain, &expected) < 1e-10, "{name}");

    let values = reference(&format!("{name}.jacobian"));
    let expected = DMatrix::from_row_slice(10, width, &values);
    let parts = [
        result.jacobian_rotation.unwrap(),
        result.jacobian_translation.unwrap(),
        result.jacobian_intrinsics.unwrap(),
        result.jacobian_distortion.unwrap(),
    ];
    let ours = parts.iter().flat_map(|m| m.column_iter());
    let mut count = 0;
    for (ours, &column) in ours.zip(columns) {
        let error = (ours - expected.column(column)).amax();
        let scale = expected.column(column).amax().max(1.0);
        assert!(
            error < 1e-9 * scale,
            "{name}: cv2's column {column} differs by {error:e}, scale {scale}"
        );
        count += 1;
    }
    assert_eq!(count, 10 + lens.coefficients().as_ref().len());

    let ideal = project_points_with_distortion(&object(), &k, &pose(), &Distortion::none());
    let undistorted = undistort_points(&plain, &k, lens).unwrap();
    assert!(distance(&undistorted, &ideal.unwrap()) < 1e-9, "{name}");
    let expected = points(&reference(&format!("{name}.undistorted")));
    assert!(distance(&undistorted, &expected) < 1e-8, "{name}");
}

fn check_pinhole<L: LensModel>(name: &str, lens: &L) {
    let n = lens.coefficients().as_ref().len();
    let cv2_width = reference(&format!("{name}.jacobian")).len() / 10;
    let columns: Vec<usize> = (0..10 + n).collect();
    // cv2 returns the derivatives of the coefficients it was given.
    if cv2_width == 10 + n {
        check_projection(name, lens, cv2_width, &columns);
    } else {
        let expected = points(&reference(&format!("{name}.pixels")));
        let ours = project_points_with_distortion(&object(), &camera(), &pose(), lens).unwrap();
        assert!(distance(&ours, &expected) < 1e-10, "{name}");
    }

    let rectify = Rotation3::from_scaled_axis(Vector3::new(0.02, -0.05, 0.01)).into_inner();
    let new = CameraIntrinsics::new(500.0, 510.0, 320.0, 240.0, 640, 480);
    let (map_x, map_y) =
        init_undistort_rectify_map((640, 480), &camera(), lens, &rectify, &new).unwrap();
    let mut expected = reference(&format!("{name}.map")).into_iter();
    for y in (0..480).step_by(97) {
        for x in (0..640).step_by(131) {
            for map in [&map_x, &map_y] {
                let ours = f64::from(map[y * 640 + x]);
                let cv2 = expected.next().unwrap();
                assert!(
                    (ours - cv2).abs() < 1e-4,
                    "{name}, ({x}, {y}): {ours}, {cv2}"
                );
            }
        }
    }
    assert_eq!(expected.next(), None);
}

#[test]
fn pinhole_models_match_opencv() {
    check_pinhole("brown", &Distortion::new(-0.2, 0.05, 1e-3, -5e-4, 0.01));
    for (name, n) in [("rational", 8), ("prism", 12), ("tilted", 14)] {
        let lens = ExtendedDistortion::from_slice(&RATIONAL_PRISM_TILT[..n]).unwrap();
        check_pinhole(name, &lens);
    }
}

#[test]
fn the_fisheye_model_matches_opencv() {
    let lens = FisheyeDistortion::new(0.05, -0.02, 0.01, -3e-3);
    // cv2: fx, fy, cx, cy, k1..k4, rvec, tvec, skew.
    let columns = [8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7];
    check_projection("fisheye", &lens, 15, &columns);
}

/// A board seen by a lens with every coefficient, and by a fisheye 65 degrees
/// off its axis.
#[test]
fn pnp_recovers_the_pose_through_every_lens() {
    fn check<L: LensModel>(lens: &L) {
        let k = camera();
        let pose = pose();
        let mut board: Vec<Point3<f64>> = (0..30)
            .map(|i| Point3::new((i % 6) as f64 * 0.3 - 0.8, (i / 6) as f64 * 0.3 - 0.6, 0.0))
            .collect();
        board.push(Point3::new(0.2, 0.1, 0.5));
        let mut pixels = project_points_with_distortion(&board, &k, &pose, lens).unwrap();
        let error = |found: &Pose| {
            (found.translation - pose.translation).norm() + found.rotation.angle_to(&pose.rotation)
        };
        let found = solve_pnp_lens(&board, &pixels, &k, lens).unwrap();
        assert!(error(&found) < 1e-9, "{lens:?}: {}", error(&found));
        let start = Pose::new(
            Rotation3::from_scaled_axis(Vector3::new(0.2, -0.3, 0.1)).into_inner(),
            Vector3::new(0.3, 0.0, 3.5),
        );
        let found = solve_pnp_refine_lens(&start, &board, &pixels, &k, lens, 50).unwrap();
        assert!(error(&found) < 1e-9, "{lens:?}: {}", error(&found));
        for i in [2, 9, 17, 23, 28] {
            pixels[i].x += 25.0;
        }
        let (found, inliers) = solve_pnp_ransac_lens(&board, &pixels, &k, lens, 0.5, 200).unwrap();
        assert!(error(&found) < 1e-9, "{lens:?}: {}", error(&found));
        assert_eq!(inliers.iter().filter(|&&i| !i).count(), 5);
        assert!(!inliers[17]);
    }
    check(&ExtendedDistortion::from_slice(&RATIONAL_PRISM_TILT).unwrap());
    check(&FisheyeDistortion::new(0.05, -0.02, 0.01, -3e-3));
    check(&Distortion::new(-0.2, 0.05, 1e-3, -5e-4, 0.01));
}

#[test]
fn bad_input_is_an_error() {
    let k = camera();
    let lens = FisheyeDistortion::none();
    let object = object();
    let good = project_points_with_distortion(&object, &k, &pose(), &lens).unwrap();
    assert!(solve_pnp_lens(&[], &[], &k, &lens).is_err());
    assert!(solve_pnp_lens(&object[..3], &good[..3], &k, &lens).is_err());
    assert!(solve_pnp_lens(&object, &good[..4], &k, &lens).is_err());
    for bad in [f64::NAN, 1e9] {
        // NaN, and a pixel further out than the lens can see.
        let mut pixels = good.clone();
        pixels[1].x = bad;
        assert!(solve_pnp_lens(&object, &pixels, &k, &lens).is_err());
        assert!(undistort_points(&pixels, &k, &lens).is_err());
    }
}
