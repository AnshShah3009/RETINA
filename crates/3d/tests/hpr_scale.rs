//! Hidden point removal must not depend on the unit of length.
//!
//! The hull compared unnormalised plane distances with an absolute 1e-10. A
//! sphere of 3 cm made it add facets without end.

use cv_3d::hidden_point_removal::hidden_point_removal;
use nalgebra::Point3;
use std::collections::HashSet;
use std::f64::consts::PI;

fn sphere_points(n: usize) -> Vec<Point3<f64>> {
    let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
    (0..n)
        .map(|i| {
            let theta = 2.0 * PI * (i as f64) / golden;
            let phi = (1.0 - 2.0 * (i as f64 + 0.5) / n as f64).acos();
            Point3::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos())
        })
        .collect()
}

/// The answer, or a panic after 60 s: the old code did not return.
fn visible(points: &[Point3<f64>], eye: Point3<f64>, radius: f64) -> Vec<usize> {
    let points = points.to_vec();
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let result = hidden_point_removal(&points, &eye, radius);
        let _ = send.send(result.map(|r| r.visible_indices));
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("hidden_point_removal does not end")
        .unwrap()
}

#[test]
fn the_unit_of_length_does_not_change_what_is_visible() {
    let points = sphere_points(3000);
    let eye = Point3::new(0.3, 0.2, 5.0);
    for radius in [0.0, 100.0] {
        let want: HashSet<usize> = visible(&points, eye, radius).into_iter().collect();
        for s in [1e3, 1e-1, 3e-2, 1e-2, 1e-3, 1e-4] {
            let scaled: Vec<_> = points.iter().map(|p| p * s).collect();
            let got: HashSet<usize> = visible(&scaled, eye * s, radius * s).into_iter().collect();
            // Rounding moves points that are within 1e-16 of a facet.
            let differ = got.symmetric_difference(&want).count();
            assert!(differ <= 3, "radius {radius}, scale {s}: {differ} differ");
        }
    }
}

/// Open3D 0.20 `hidden_point_removal(eye, 100)` marks 1265 of these points.
#[test]
fn the_visible_part_of_a_sphere_equals_open3d() {
    let points = sphere_points(3000);
    let got = visible(&points, Point3::new(0.3, 0.2, 5.0), 100.0);
    assert_eq!(got.len(), 1265);
    // Beyond the horizon, n . (eye - p) < 0, only its fringe is seen.
    let eye = Point3::new(0.3, 0.2, 5.0);
    for &i in &got {
        let p = points[i];
        assert!(p.coords.dot(&(eye - p)) > -0.25, "{p:?} is behind the ball");
    }
}

#[test]
fn points_that_are_not_finite_are_hidden_and_change_nothing() {
    let points = sphere_points(500);
    let eye = Point3::new(0.3, 0.2, 5.0);
    let want = visible(&points, eye, 0.0);
    let mut dirty = points.clone();
    dirty.push(Point3::new(f64::NAN, 0.0, 0.0));
    dirty.push(Point3::new(0.0, f64::INFINITY, 0.0));
    assert_eq!(visible(&dirty, eye, 0.0), want);
}
