//! What is visible does not depend on the unit of length.
//!
//! Each point used to be a disc with the radius 1, in any unit: of the ball
//! below 1, 111, 235 and 300 points were visible at 0.1, 1, 10 and 1000 times
//! the size.

use cv_3d::visibility::depth_buffer_visibility;
use nalgebra::{Point3, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};

fn see(points: &[Point3<f64>], eye: Point3<f64>) -> Vec<bool> {
    let up = Vector3::y();
    depth_buffer_visibility(points, &eye, &Point3::origin(), &up, (512, 512), 60.0).unwrap()
}

fn golden_ball(n: usize) -> Vec<Point3<f64>> {
    let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
    (0..n)
        .map(|i| {
            let theta = std::f64::consts::TAU * i as f64 / golden;
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            Point3::new(r * theta.cos(), r * theta.sin(), z)
        })
        .collect()
}

/// Uniformly random directions.
fn random_ball(n: usize) -> Vec<Point3<f64>> {
    let mut rng = StdRng::seed_from_u64(2);
    let mut points = Vec::new();
    while points.len() < n {
        let v = Vector3::from_fn(|_, _| 2.0 * rng.random::<f64>() - 1.0);
        if (0.1..1.0).contains(&v.norm()) {
            points.push(Point3::from(v.normalize()));
        }
    }
    points
}

/// Seen from (0, 0, 5), the points of the unit ball with z > 0.2 are in front
/// of the horizon.
#[test]
fn a_ball_hides_its_back_in_any_unit() {
    for (points, tolerated) in [(golden_ball(300), 0.0), (random_ball(3000), 0.15)] {
        let eye = Point3::new(0.0, 0.0, 5.0);
        let want = see(&points, eye);
        let through = (points.iter().zip(&want))
            .filter(|(p, visible)| p.z < -0.2 && **visible)
            .count();
        assert!(through <= points.len() / 500, "{through} of the back");
        let front = points.iter().filter(|p| p.z > 0.2).count();
        let missed = (points.iter().zip(&want))
            .filter(|(p, visible)| p.z > 0.2 && !**visible)
            .count();
        assert!(
            missed as f64 <= tolerated * front as f64,
            "{missed}/{front}"
        );

        for scale in [1e-6, 1e-3, 0.1, 10.0, 1e3, 1e7] {
            let scaled: Vec<_> = points.iter().map(|p| p * scale).collect();
            let got = see(&scaled, eye * scale);
            let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert!(differ <= points.len() / 200, "scale {scale}: {differ}");
        }
    }
}

#[test]
fn odd_input_is_no_problem() {
    let eye = Point3::new(0.0, 0.0, 5.0);
    let mut points = golden_ball(300);
    let want = see(&points, eye);
    // Behind the eye, at the eye, and not finite.
    points.push(Point3::new(0.0, 0.0, 9.0));
    points.push(eye);
    points.push(Point3::new(f64::NAN, 0.0, 0.0));
    let got = see(&points, eye);
    assert_eq!(got[300..], [false; 3]);
    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert!(differ <= 1, "{differ}");
    assert!(see(&[], eye).is_empty());
    assert_eq!(see(&[Point3::origin()], eye), [true]);

    let along = depth_buffer_visibility(
        &points,
        &eye,
        &Point3::origin(),
        &Vector3::z(),
        (64, 64),
        60.0,
    );
    assert!(along.is_err(), "there is no upright image of this view");
}

/// A stray point in front of the ball hides what is right behind it, not all.
/// The ball is dense on one side and sparse on the other.
#[test]
fn a_stray_point_and_uneven_density() {
    let eye = Point3::new(0.0, 0.0, 5.0);
    let mut points: Vec<_> = (golden_ball(6000).into_iter().enumerate())
        .filter(|(i, p)| p.x > 0.0 || i % 20 == 0)
        .map(|(_, p)| p)
        .collect();
    let want = see(&points, eye);
    let through = (points.iter().zip(&want))
        .filter(|(p, visible)| p.z < -0.3 && **visible)
        .count();
    // One, at the border between the two densities.
    assert!(through <= 2, "{through} of the back");
    points.push(Point3::new(0.0, 0.0, 2.5));
    let got = see(&points, eye);
    let hidden = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert!(hidden < want.iter().filter(|v| **v).count() / 5, "{hidden}");
}
