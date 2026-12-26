//! Epipolar lines, distances and corrections, and the parts of a projection
//! matrix, against OpenCV 5.1 and scenes with a known answer.

use cv_calib3d::{correct_matches, decompose_projection, epipolar_lines, sampson_distances};
use nalgebra::{Matrix3, Matrix3x4, Point2, Rotation3, Vector2, Vector3};

/// Two cameras with rounded, noisy pixels. The expected values below are those
/// of `cv2.computeCorrespondEpilines`, `cv2.sampsonDistance` and
/// `cv2.correctMatches` for this input.
#[rustfmt::skip]
const F: [f64; 9] = [
    4.3626e-08, -6.944013e-06, 0.003926539062,
    1.2342268e-05, 3.83471e-07, 0.011328343749,
    -0.006066550719, -0.011926159187, 1.0,
];
const FIRST: [[f64; 2]; 3] = [[406.0, 192.75], [167.0, 354.0], [340.5, 252.67]];
const SECOND: [[f64; 2]; 3] = [[228.07, 193.96], [-3.52, 315.34], [185.2, 235.67]];

fn matches() -> (Matrix3<f64>, Vec<Point2<f64>>, Vec<Point2<f64>>) {
    (
        Matrix3::from_row_slice(&F),
        FIRST.map(Point2::from).to_vec(),
        SECOND.map(Point2::from).to_vec(),
    )
}

fn residual(f: &Matrix3<f64>, a: &Point2<f64>, b: &Point2<f64>) -> f64 {
    (b.to_homogeneous().transpose() * f * a.to_homogeneous())[0]
}

#[test]
fn epipolar_lines_match_opencv() {
    let (f, first, second) = matches();
    let expected = [
        [0.15679806033703028, 0.9876306841499735, -226.35755598719174],
        [0.10845928060520495, 0.994100892490597, -311.2690240684676],
        [0.13858327247108743, 0.990350784616847, -258.4937982645804],
    ];
    for (line, e) in epipolar_lines(&first, &f).iter().zip(expected) {
        assert!((line - Vector3::from(e)).amax() < 1e-9, "{line}");
    }
    let expected = [
        [-0.2630149262956101, -0.9647917643438478, 293.89835992515873],
        [-0.18152955501877902, -0.9833854893451928, 380.5110680679819],
        [
            -0.23341027165608344,
            -0.9723783446197439,
            325.83099035596655,
        ],
    ];
    for (line, e) in epipolar_lines(&second, &f.transpose()).iter().zip(expected) {
        assert!((line - Vector3::from(e)).amax() < 1e-9, "{line}");
    }
}

#[test]
fn an_epipole_has_no_line() {
    // Forward motion: the epipole is the origin.
    let f = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let origin = Point2::origin();
    assert!(epipolar_lines(&[origin], &f)[0].iter().all(|v| v.is_nan()));
    // Any match agrees with it.
    let far = Point2::new(5.0, 7.0);
    assert_eq!(sampson_distances(&f, &[origin], &[far]).unwrap(), [0.0]);
    let (a, b) = correct_matches(&f, &[origin], &[far]).unwrap();
    assert_eq!((a[0], b[0]), (origin, far));
}

#[test]
fn sampson_distances_are_the_root_of_opencvs() {
    let (f, first, second) = matches();
    let expected = [0.739055374890945, 1.3726866512278244, 0.43152191907078946];
    let found = sampson_distances(&f, &first, &second).unwrap();
    for (d, e) in found.iter().zip(expected) {
        assert!((d - e).abs() < 1e-9, "{d} instead of {e}");
    }
    assert!(sampson_distances(&f, &first, &second[1..]).is_err());
}

#[test]
fn corrected_matches_are_opencvs() {
    let (f, first, second) = matches();
    let expected = (
        [
            [406.12506627181625, 193.20789089340124],
            [167.16559398721182, 354.89184444725134],
            [340.5655402417822, 252.94268698188583],
        ],
        [
            [227.9812983698105, 193.40055123614914],
            [-3.631246371961599, 314.3158807061593],
            [185.1545932873225, 235.34521248703467],
        ],
    );
    let (a, b) = correct_matches(&f, &first, &second).unwrap();
    for i in 0..3 {
        assert!(
            (a[i] - Point2::from(expected.0[i])).amax() < 1e-5,
            "{}",
            a[i]
        );
        assert!(
            (b[i] - Point2::from(expected.1[i])).amax() < 1e-5,
            "{}",
            b[i]
        );
        assert!(residual(&f, &a[i], &b[i]).abs() < 1e-12);
    }
}

/// Forward motion with points around the epipole, where OpenCV's polynomial has
/// a vanishing leading coefficient and `cv2.correctMatches` raises an error or
/// returns a match that is not the nearest one.
#[test]
fn corrections_near_the_epipole_are_the_smallest() {
    let f = Matrix3::new(0.0, -1.0, 10.0, 1.0, 0.0, -20.0, -10.0, 20.0, 0.0);
    let epipole = Vector2::new(20.0, 10.0);
    for (a, b) in [
        ([1.0, 0.2], [3.0, 1.0]),
        ([0.5, -0.4], [4.0, 0.1]),
        ([-0.3, 0.6], [-2.0, 1.5]),
        // At right angles every line through the epipole is as good, and beside
        // that the best one turns quickly.
        ([1.0, 0.0], [0.0, 1.0]),
        ([1.0, 0.0], [1e-3, 1.0]),
        ([1.0, 0.0], [-1e-6, 1.0]),
        ([0.0, 1.0], [1.0, 1e-9]),
        ([0.0, 1.0], [1.0, 1e-13]),
    ] {
        let (a, b) = (Vector2::from(a), Vector2::from(b));
        // Both points move onto one line through the epipole. The best line is
        // the major axis of their scatter.
        let scatter = a * a.transpose() + b * b.transpose();
        let best = scatter.symmetric_eigenvalues().min();
        let (first, second) = (Point2::from(a + epipole), Point2::from(b + epipole));
        let (ca, cb) = correct_matches(&f, &[first], &[second]).unwrap();
        let cost = (ca[0] - first).norm_squared() + (cb[0] - second).norm_squared();
        assert!(
            (cost - best).abs() < 1e-9 * best,
            "{cost} instead of {best}"
        );
        assert!(residual(&f, &ca[0], &cb[0]).abs() < 1e-10);
    }
}

/// The least sum of squared distances of a match from two epipolar lines that
/// belong together, by a search over all of them.
fn least_cost(f: &Matrix3<f64>, a: &Point2<f64>, b: &Point2<f64>) -> f64 {
    let epipole = f.row(0).cross(&f.row(1)).transpose();
    let cost = |angle: f64| {
        let direction = Vector3::new(angle.cos(), angle.sin(), 0.0);
        let first = epipole.cross(&direction);
        // The direction is a point of the line, and `F` maps it to the other line.
        let second = f * direction;
        (first.dot(&a.to_homogeneous()) / first.xy().norm()).powi(2)
            + (second.dot(&b.to_homogeneous()) / second.xy().norm()).powi(2)
    };
    let (mut middle, mut width) = (0.0, std::f64::consts::FRAC_PI_2);
    for _ in 0..8 {
        let angles = (-1000..=1000).map(|i| middle + width * f64::from(i) / 1000.0);
        middle = angles.min_by(|x, y| cost(*x).total_cmp(&cost(*y))).unwrap();
        width /= 100.0;
    }
    cost(middle)
}

/// Wrong matches around the epipoles of a camera that moves forward and turns.
/// Iterating to a stationary point, as Lindstrom does, needs hundreds of steps
/// for some of them.
#[test]
fn corrections_of_wrong_matches_are_the_smallest() {
    let k = Matrix3::new(600.0, 0.0, 330.0, 0.0, 590.0, 235.0, 0.0, 0.0, 1.0);
    let back = k.try_inverse().unwrap();
    let r = Rotation3::new(Vector3::new(0.05, -0.2, 0.1)).into_inner();
    let t = Vector3::new(0.3, 0.2, 1.0);
    let f = back.transpose() * t.cross_matrix() * r * back;
    let project = |x: Vector3<f64>| Point2::new(x.x / x.z, x.y / x.z);
    let (epipole1, epipole2) = (project(k * r.transpose() * t), project(k * t));
    let offset = |i: f64| 40.0 * Vector2::new((12.9 * i).sin(), (78.2 * i).sin());
    let first: Vec<_> = (1..401).map(|i| epipole1 + offset(f64::from(i))).collect();
    let second: Vec<_> = (1..401)
        .map(|i| epipole2 + offset(f64::from(i) + 0.5))
        .collect();
    let (a, b) = correct_matches(&f, &first, &second).unwrap();
    for i in 0..400 {
        let cost = (a[i] - first[i]).norm_squared() + (b[i] - second[i]).norm_squared();
        let least = least_cost(&f, &first[i], &second[i]);
        assert!(
            (cost - least).abs() < 1e-7 * least,
            "{i}: {cost} instead of {least}"
        );
        assert!(sampson_distances(&f, &a[i..=i], &b[i..=i]).unwrap()[0] < 1e-9);
    }
}

#[test]
fn matches_that_cannot_be_corrected_are_refused() {
    let (f, first, second) = matches();
    assert!(correct_matches(&f, &first, &second[1..]).is_err());
    assert!(correct_matches(&(f * f64::NAN), &first, &second).is_err());
    assert!(correct_matches(&f, &[Point2::new(f64::NAN, 0.0)], &second[..1]).is_err());
    let none = correct_matches(&f, &[], &[]).unwrap();
    assert!(none.0.is_empty() && none.1.is_empty());
    // With this matrix `x2' F x1` is 1 for every match.
    let mut constant = Matrix3::zeros();
    constant[(2, 2)] = 1.0;
    let (a, _) = correct_matches(&constant, &first, &second).unwrap();
    assert!(a.iter().all(|p| p.x.is_nan() && p.y.is_nan()));
}

#[test]
fn a_projection_matrix_falls_apart_into_its_factors() {
    let k = Matrix3::new(600.0, 2.0, 330.0, 0.0, 590.0, 235.0, 0.0, 0.0, 1.0);
    let t = Vector3::new(-0.4, 0.05, 0.1);
    for vector in [[0.05, -0.2, 0.1], [2.0, -1.5, 0.7], [0.0; 3]] {
        let r = Rotation3::new(Vector3::from(vector)).into_inner();
        let mut p = Matrix3x4::zeros();
        p.fixed_columns_mut::<3>(0).copy_from(&(k * r));
        p.set_column(3, &(k * t));
        // For a factor of -2.5 the K of cv2.decomposeProjectionMatrix has -2.5
        // as its last entry.
        for scale in [1.0, -2.5, 1e-150, 1e150] {
            let (camera, pose) = decompose_projection(&(p * scale)).unwrap();
            assert!((camera - k).amax() < 1e-9, "{camera}");
            assert!((pose.rotation_matrix() - r).amax() < 1e-12);
            assert!((pose.translation - t).amax() < 1e-12);
        }
    }
    // Without skew the entry is 0, not a rounding error.
    let r = Rotation3::new(Vector3::new(0.3, -0.5, 0.9)).into_inner();
    let k = Matrix3::new(600.0, 0.0, 330.0, 0.0, 590.0, 235.0, 0.0, 0.0, 1.0);
    let p = (k * r).insert_column(3, 1.0);
    assert_eq!(decompose_projection(&p).unwrap().0[(0, 1)], 0.0);

    assert!(decompose_projection(&Matrix3x4::zeros()).is_err());
    assert!(decompose_projection(&Matrix3x4::from_element(f64::NAN)).is_err());
}
