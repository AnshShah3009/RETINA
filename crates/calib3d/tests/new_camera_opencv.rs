//! The camera matrices for undistorted images against cv2 5.1.0.
//! `fixtures/new_camera_cv2.py` made the values.

use cv_calib3d::{
    default_new_camera_matrix, fisheye_new_camera_matrix, get_optimal_new_camera_matrix,
    init_undistort_rectify_map,
};
use cv_core::{CameraIntrinsics, Distortion, ExtendedDistortion, FisheyeDistortion};
use nalgebra::{Matrix3, Rotation3, Vector3};

const REFERENCE: &str = include_str!("fixtures/new_camera_cv2.txt");

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(600.0, 590.0, 330.0, 235.0, 640, 480)
}

fn lens(name: &str) -> ExtendedDistortion {
    let coefficients: &[f64] = match name {
        "none" => &[],
        "brown" => &[-0.2, 0.05, 1e-3, -5e-4, 0.01],
        "pincushion" => &[0.15, 0.02, -1e-3, 2e-3, 0.0],
        "full" => &[
            0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, -1e-3, -3e-3, 5e-4, 0.03, -0.05,
        ],
        _ => panic!("{name}"),
    };
    ExtendedDistortion::from_slice(coefficients).unwrap()
}

fn assert_camera(k: &CameraIntrinsics, expected: &[f64], size: (u32, u32), what: &str) {
    for (ours, cv2) in [k.fx, k.fy, k.cx, k.cy].iter().zip(expected) {
        assert!((ours - cv2).abs() < 1e-8, "{what}: {ours}, cv2 {cv2}");
    }
    assert_eq!((k.width, k.height), size, "{what}");
}

#[test]
fn matches_opencv() {
    let (mut pinhole, mut fisheye) = (0, 0);
    for line in REFERENCE.lines() {
        let (name, values) = line.split_once(' ').unwrap();
        let v: Vec<f64> = values.split(' ').map(|v| v.parse().unwrap()).collect();
        let new = (v[2] as u32, v[3] as u32);
        if name == "fisheye" {
            let k = fisheye_new_camera_matrix(
                &camera(),
                &FisheyeDistortion::new(0.05, -0.02, 0.01, -3e-3),
                (640, 480),
                &Rotation3::from_scaled_axis(Vector3::new(0.02, -0.05, 0.01)).into_inner(),
                v[1],
                Some(new),
                v[0],
            )
            .unwrap();
            assert_camera(&k, &v[4..], new, line);
            fisheye += 1;
            continue;
        }
        let (k, region) = get_optimal_new_camera_matrix(
            &camera(),
            &lens(name),
            (640, 480),
            v[1],
            Some(new),
            v[0] == 1.0,
        )
        .unwrap();
        assert_camera(&k, &v[4..], new, line);
        let region = [region.x, region.y, region.w, region.h].map(f64::from);
        assert_eq!(region, v[8..], "{line}");
        pinhole += 1;
    }
    assert_eq!((pinhole, fisheye), (48, 6));
}

/// With `alpha = 0` every pixel comes from inside the image, and with
/// `alpha = 1` the image border lies inside the new one.
#[test]
fn alpha_keeps_valid_pixels_or_all_pixels() {
    let lens = Distortion::new(-0.2, 0.05, 1e-3, -5e-4, 0.01);
    let map = |alpha| {
        let (k, region) =
            get_optimal_new_camera_matrix(&camera(), &lens, (640, 480), alpha, None, false)
                .unwrap();
        let (x, y) =
            init_undistort_rectify_map((640, 480), &camera(), &lens, &Matrix3::identity(), &k)
                .unwrap();
        (x, y, region)
    };
    // The border is only sampled, and between the samples cv2's own map goes
    // 0.0105 px outside the image.
    let inside = |x: f32, y: f32| (-0.02..=639.02).contains(&x) && (-0.02..=479.02).contains(&y);
    let (x, y, region) = map(0.0);
    assert_eq!((region.w, region.h), (640.0, 480.0));
    assert!(x.iter().zip(&y).all(|(&x, &y)| inside(x, y)));
    let (x, y, region) = map(1.0);
    assert!(region.w < 640.0 && region.h < 480.0);
    assert!(!inside(x[0], y[0]) && !inside(x[640 * 480 - 1], y[640 * 480 - 1]));
    for (i, (&x, &y)) in x.iter().zip(&y).enumerate() {
        let (column, row) = ((i % 640) as f32, (i / 640) as f32);
        if (region.x..region.x + region.w).contains(&column)
            && (region.y..region.y + region.h).contains(&row)
        {
            assert!(inside(x, y), "({column}, {row})");
        }
    }
}

#[test]
fn the_default_camera_matrix() {
    let k = default_new_camera_matrix(&camera(), (640, 480), false);
    assert_camera(&k, &[600.0, 590.0, 330.0, 235.0], (640, 480), "unchanged");
    let k = default_new_camera_matrix(&camera(), (321, 201), true);
    assert_camera(&k, &[600.0, 590.0, 160.0, 100.0], (321, 201), "centred");
}

#[test]
fn bad_input_is_an_error() {
    let none = Distortion::none();
    let optimal = |k: &CameraIntrinsics, lens: &Distortion, size, alpha, new| {
        get_optimal_new_camera_matrix(k, lens, size, alpha, new, false)
    };
    for size in [(0, 480), (640, 0), (1, 1)] {
        assert!(optimal(&camera(), &none, size, 0.0, None).is_err());
        assert!(optimal(&camera(), &none, (640, 480), 0.0, Some(size)).is_err());
    }
    for alpha in [f64::NAN, -0.1, 1.1] {
        assert!(optimal(&camera(), &none, (640, 480), alpha, None).is_err());
    }
    let flat = CameraIntrinsics::new(0.0, 590.0, 330.0, 235.0, 640, 480);
    assert!(optimal(&flat, &none, (640, 480), 0.0, None).is_err());
    let nan = CameraIntrinsics::new(600.0, f64::NAN, 330.0, 235.0, 640, 480);
    assert!(optimal(&nan, &none, (640, 480), 0.0, None).is_err());
    // The corners lie beyond the radius where this barrel folds back.
    let folded = Distortion::new(-0.6, 0.0, 0.0, 0.0, 0.0);
    assert!(optimal(&camera(), &folded, (640, 480), 0.0, None).is_err());
}
