//! The examples have to do what they print. Each test runs the code of the
//! example itself and compares the result with the truth of its scene.

#[allow(dead_code)]
#[path = "../src/bundle_adjustment.rs"]
mod bundle_adjustment;
#[allow(dead_code)]
#[path = "../src/features_demo.rs"]
mod features_demo;
#[allow(dead_code)]
#[path = "../src/imgproc_demo.rs"]
mod imgproc_demo;
#[allow(dead_code)]
#[path = "../src/kalman_filter.rs"]
mod kalman_filter;
#[allow(dead_code)]
#[path = "../src/registration_icp.rs"]
mod registration_icp;

/// All target normals were (0, 0, 1), so the shift in x and y could not be seen,
/// and the example printed the identity with an RMSE of 0.14.
#[test]
fn registration_finds_the_shift() {
    let (source, target) = registration_icp::scene().unwrap();
    let result = registration_icp::register(&source, &target).expect("a result");
    for (row, shift) in registration_icp::SHIFT.into_iter().enumerate() {
        for column in 0..3 {
            let identity = f32::from(row == column);
            assert!((result.transformation[(row, column)] - identity).abs() < 1e-4);
        }
        let found = result.transformation[(row, 3)];
        assert!((found - shift).abs() < 1e-4, "row {row}: {found}");
    }
    assert!(result.inlier_rmse < 1e-4, "{}", result.inlier_rmse);
}

/// The filter knows that the point moves evenly, so its error is a fraction of
/// that of the measurements: sqrt(2 * 2^2 / 3) = 1.63 for errors in -2..2.
#[test]
fn the_kalman_filter_learns_the_velocity() {
    let track = kalman_filter::track(200);
    for axis in 0..2 {
        let error = track.velocity[axis] - kalman_filter::VELOCITY[axis];
        assert!(error.abs() < 0.1, "{}", track.velocity);
    }
    assert!((track.measured_error - 1.63).abs() < 0.2);
    assert!(track.filtered_error < 0.4 * track.measured_error);
}

/// The observations are exact, so the error goes down to rounding.
#[test]
fn bundle_adjustment_removes_the_disturbance() {
    let mut state = bundle_adjustment::disturbed_scene();
    let (before, after) = bundle_adjustment::refine(&mut state).unwrap();
    assert!(before > 1.0, "{before}");
    assert!(after < 1e-6, "{after}");
}

#[test]
fn the_matches_show_the_motion() {
    let motion = features_demo::estimate_motion();
    assert!(motion.features.0 >= 100 && motion.features.1 >= 100);
    assert!(motion.matches >= 50, "{}", motion.matches);
    let (dx, dy) = features_demo::SHIFT;
    assert!(
        (motion.shift.0 - dx as f32).abs() < 0.5,
        "{:?}",
        motion.shift
    );
    assert!(
        (motion.shift.1 - dy as f32).abs() < 0.5,
        "{:?}",
        motion.shift
    );
}

#[test]
fn every_disc_is_found_at_its_size() {
    let (threshold, discs) = imgproc_demo::find_discs();
    // Halfway between the levels 60 and 180, give or take the noise.
    assert!((90..=150).contains(&threshold), "{threshold}");
    assert_eq!(discs.len(), imgproc_demo::DISCS.len());
    for (x, y, r) in imgproc_demo::DISCS {
        let area = std::f64::consts::PI * r * r;
        let found = discs.iter().any(|d| {
            let distance = (d.centroid.0 - x).hypot(d.centroid.1 - y);
            distance < 1.0 && (d.area as f64 / area - 1.0).abs() < 0.05
        });
        assert!(found, "no disc at ({x}, {y}) of radius {r}: {discs:?}");
    }
}
