//! `get_affine_transform`, `get_perspective_transform` and
//! `perspective_transform` against OpenCV 5.1 (`cv2.getAffineTransform`,
//! `getPerspectiveTransform`, `perspectiveTransform`).

use cv_imgproc::*;
use nalgebra::{Matrix3, Matrix4, Point2, Point3};

const PAGE: [[f32; 2]; 4] = [[56.5, 65.0], [368.0, 52.0], [28.0, 387.0], [389.0, 390.25]];
const FLAT: [[f32; 2]; 4] = [[0.0, 0.0], [300.0, 0.0], [0.0, 300.0], [300.0, 300.0]];

fn points<const N: usize>(p: [[f32; 2]; N]) -> [Point2<f32>; N] {
    p.map(Point2::from)
}

fn assert_close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance * w.abs().max(1e-3), "{g} {w}");
    }
}

#[test]
fn perspective_transform_equals_opencv() {
    let (page, flat) = (points(PAGE), points(FLAT));
    let forward = Matrix3::new(
        1.0590014553370164,
        9.3731495270512305e-02,
        -65.926129419124720,
        4.7084002641777825e-02,
        1.1282051402241382,
        -75.993580263829429,
        1.8612143901109479e-04,
        5.2004083539352838e-04,
        1.0,
    );
    let m = get_perspective_transform(&page, &flat).unwrap();
    assert_close(m.as_slice(), forward.as_slice(), 1e-12);
    let back = Matrix3::new(
        0.98098661640992024,
        -0.10754396099639463,
        56.5,
        -5.1436673768163438e-02,
        0.89995787241887915,
        65.0,
        -1.5583346990057903e-04,
        -4.4799860701409374e-04,
        1.0,
    );
    let m = get_perspective_transform(&flat, &page).unwrap();
    assert_close(m.as_slice(), back.as_slice(), 1e-12);
}

#[test]
fn affine_transform_equals_opencv() {
    let [a, b, c, _] = points(PAGE);
    let dst = points([[10.5, 20.0], [200.0, 50.0], [-3.0, 250.0]]);
    let m = get_affine_transform(&[a, b, c], &dst).unwrap();
    let want = [
        0.60884597103044558,
        1.1963075075676071e-02,
        -24.677397243139115,
        0.12658544517549347,
        0.72548970555124703,
        -34.308908513246443,
    ];
    assert_close(m.as_flattened(), &want, 1e-12);
    // A flat target is a valid affine map.
    let line = points([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]);
    let src = points([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    let m = get_affine_transform(&src, &line).unwrap();
    assert_eq!(m, [[1.0, 2.0, 1.0], [1.0, 2.0, 1.0]]);
}

#[test]
fn points_map_like_opencv() {
    let m = get_perspective_transform(&points(PAGE), &points(FLAT)).unwrap();
    let p = points([[0.0, 0.0], [100.0, 50.0], [-7.25, 1e4], [333.0, 222.0]]);
    let want = points([
        [-65.92613, -75.99358],
        [42.753193, -14.239634],
        [139.32938, 1807.648],
        [261.18784, 161.49355],
    ]);
    for (got, want) in perspective_transform(&p, &m).iter().zip(want) {
        assert!(
            (got - want).norm() <= 1e-6 * want.coords.norm(),
            "{got} {want}"
        );
    }

    let m = Matrix4::new(
        1.0, 0.5, 0.0, 2.0, 0.0, 1.0, 0.25, -1.0, 0.1, 0.0, 1.0, 3.0, 0.01, 0.02, -0.03, 1.0,
    );
    let p = [Point3::new(1.0, 2.0, 3.0), Point3::new(-4.0, 0.5, 6.0)];
    let got = perspective_transform_3d(&p, &m);
    let want = [
        Point3::new(4.1666665, 1.8229166, 6.3541665),
        Point3::new(-2.21519, 1.2658228, 10.886076),
    ];
    for (got, want) in got.iter().zip(want) {
        assert!((got - want).norm() < 1e-5, "{got} {want}");
    }
}

#[test]
fn points_at_infinity_become_the_origin() {
    let m = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0);
    let got = perspective_transform(&points([[1.0, 2.0], [3.0, 2.0]]), &m);
    assert_eq!(got, points([[0.0, 0.0], [1.5, 1.0]]));
    assert!(perspective_transform(&[], &m).is_empty());
    assert!(perspective_transform_3d(&[], &Matrix4::identity()).is_empty());
}

/// `h33` is 0 here, so no matrix ends in 1. OpenCV returns the anti-diagonal
/// `-0.577`; the sign is free.
#[test]
fn origin_that_maps_to_infinity() {
    let src = points([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]);
    let dst = points([[-1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]]);
    let m = get_perspective_transform(&src, &dst).unwrap();
    let anti_diagonal = Matrix3::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0);
    let want = anti_diagonal * m[(1, 1)];
    assert!((m - want).amax() < 1e-14, "{m}");
    assert!((m.norm() - 1.0).abs() < 1e-14);
    for (got, want) in perspective_transform(&src, &m).iter().zip(dst) {
        assert!((got - want).norm() < 1e-6);
    }
}

#[test]
fn small_quads_far_from_the_origin_keep_their_precision() {
    let at = |x: f32, y: f32| Point2::new(1e6 + x, -2e6 + y);
    let src = [at(0.0, 0.0), at(3.0, 0.5), at(3.5, 4.0), at(-1.0, 3.0)];
    let dst = points([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    let m = get_perspective_transform(&src, &dst).unwrap();
    for (got, want) in perspective_transform(&src, &m).iter().zip(dst) {
        assert!((got - want).norm() < 1e-4, "{got} {want}");
    }
}

#[test]
fn bad_points_are_errors() {
    let flat = points(FLAT);
    let line = [0.1f32, 0.2, 0.3].map(|v| Point2::new(v, 3.0 * v));
    let corner = Point2::new(5.0, 0.0);
    let quads = [
        [line[0], line[1], line[2], corner],
        [line[0], line[1], corner, line[2]],
        [line[0], corner, line[1], line[2]],
        [corner, line[0], line[1], line[2]],
        [flat[0], flat[0], flat[1], flat[2]],
        [flat[0]; 4],
        [flat[0], flat[1], flat[2], Point2::new(f32::NAN, 1.0)],
        [flat[0], flat[1], flat[2], Point2::new(1.0, f32::INFINITY)],
    ];
    for quad in quads {
        assert!(get_perspective_transform(&quad, &flat).is_err(), "{quad:?}");
        assert!(get_perspective_transform(&flat, &quad).is_err(), "{quad:?}");
    }
    let [a, b, c, _] = flat;
    let nan = Point2::new(0.0, f32::NAN);
    assert!(get_affine_transform(&line, &[a, b, c]).is_err());
    assert!(get_affine_transform(&[a, b, nan], &[a, b, c]).is_err());
    assert!(get_affine_transform(&[a, b, c], &[a, b, nan]).is_err());
}
