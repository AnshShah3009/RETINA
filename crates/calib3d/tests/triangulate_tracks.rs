//! `triangulate_tracks` on synthetic cameras.

use cv_calib3d::{Sighting, triangulate_tracks};
use nalgebra::{Matrix3, Matrix3x4, Point2, Point3, Rotation3, Vector3};

fn cameras(origin: Vector3<f64>) -> Vec<Matrix3x4<f64>> {
    let k = Matrix3::new(600.0, 0.0, 330.0, 0.0, 590.0, 235.0, 0.0, 0.0, 1.0);
    (0..6)
        .map(|i| {
            let i = f64::from(i);
            let r = Rotation3::new(Vector3::new(0.03 * i, -0.08 * i, 0.02 * i)).into_inner();
            let centre = origin + Vector3::new(0.3 * i, 0.1 * (i - 2.0), 0.05 * i);
            let mut p = Matrix3x4::zeros();
            p.fixed_columns_mut::<3>(0).copy_from(&(k * r));
            p.set_column(3, &(-k * r * centre));
            p
        })
        .collect()
}

fn see(camera: &Matrix3x4<f64>, point: &Point3<f64>) -> Point2<f64> {
    let x = camera * point.to_homogeneous();
    Point2::new(x.x / x.z, x.y / x.z)
}

fn cost(cameras: &[Matrix3x4<f64>], track: &[Sighting], point: &Point3<f64>) -> f64 {
    track
        .iter()
        .map(|(i, p)| (see(&cameras[*i], point) - p).norm_squared())
        .sum()
}

#[test]
fn exact_sightings_give_the_point() {
    // Also far from the origin of the coordinates, as in a map.
    for (origin, tolerance) in [(0.0, 1e-9), (5e5, 1e-6)] {
        let origin = Vector3::repeat(origin);
        let cameras = cameras(origin);
        let truth: Vec<Point3<f64>> = (0..40)
            .map(|i| {
                let i = f64::from(i);
                Point3::from(origin + Vector3::new((1.7 * i).sin(), (2.9 * i).cos(), 5.0 + i.sin()))
            })
            .collect();
        // Every point is seen by another choice of at least two cameras.
        let tracks: Vec<Vec<Sighting>> = truth
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (0..6)
                    .filter(|view| view % 3 != i % 4 || i % 2 == 0)
                    .map(|view| (view, see(&cameras[view], p)))
                    .collect()
            })
            .collect();
        for (found, p) in triangulate_tracks(&cameras, &tracks).iter().zip(&truth) {
            let error = (found.unwrap() - p).norm();
            assert!(error < tolerance, "{error}");
        }
    }
}

/// The rays of a camera that only turns meet in its centre, whatever the pixels.
#[test]
fn a_camera_that_only_turns_decides_nothing() {
    let turn = |i: f64| Rotation3::new(Vector3::new(0.03 * i, -0.08 * i, 0.02 * i)).into_inner();
    let k = Matrix3::new(600.0, 0.0, 330.0, 0.0, 590.0, 235.0, 0.0, 0.0, 1.0);
    for centre in [
        Vector3::zeros(),
        Vector3::new(1.3, 0.2, -0.7),
        Vector3::repeat(5e5),
    ] {
        let turned = [0.0, 1.0, 2.0].map(|i| {
            let left = k * turn(i);
            let mut p = left.insert_column(3, 0.0);
            p.set_column(3, &(-left * centre));
            p
        });
        let point = Point3::from(centre + Vector3::new(0.4, -0.3, 5.0));
        for noise in [0.0, 1e-9, 0.5] {
            let track = (0..3)
                .map(|i| {
                    (
                        i,
                        see(&turned[i], &point) + nalgebra::Vector2::new(noise, 0.0),
                    )
                })
                .collect();
            assert_eq!(
                triangulate_tracks(&turned, &[track]),
                [None],
                "{centre} {noise}"
            );
        }
    }
}

/// With noise the result is the minimum of the squared distances in the images:
/// no small step lowers them.
#[test]
fn noisy_sightings_give_the_least_squares_point() {
    let cameras = cameras(Vector3::zeros());
    let truth = Point3::new(0.4, -0.3, 5.0);
    let track: Vec<Sighting> = cameras
        .iter()
        .enumerate()
        .map(|(view, camera)| {
            let i = view as f64;
            let noise = 2.0 * nalgebra::Vector2::new((7.3 * i).sin(), (4.1 * i).cos());
            (view, see(camera, &truth) + noise)
        })
        .collect();
    let found = triangulate_tracks(&cameras, std::slice::from_ref(&track))[0].unwrap();
    assert!((found - truth).norm() < 0.1);
    let least = cost(&cameras, &track, &found);
    assert!(least < cost(&cameras, &track, &truth));
    // The gradient by central differences is nothing beside the cost of a step.
    for axis in 0..3 {
        let step = Vector3::ith(axis, 1e-4);
        let (up, down) = (
            cost(&cameras, &track, &(found + step)),
            cost(&cameras, &track, &(found - step)),
        );
        assert!(up > least && down > least);
        assert!((up - down).abs() < 1e-3 * (up + down - 2.0 * least));
    }
}

#[test]
fn undecided_points_are_none() {
    let cameras = cameras(Vector3::zeros());
    let p = Point2::new(320.0, 240.0);
    let turned = [cameras[0], cameras[0]];
    let sideways =
        |x: f64| Matrix3x4::new(1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    let none = |cameras: &[Matrix3x4<f64>], track: Vec<Sighting>| {
        assert_eq!(triangulate_tracks(cameras, &[track]), [None]);
    };
    none(&cameras, vec![]);
    none(&cameras, vec![(0, p)]);
    none(&cameras, vec![(0, p), (6, p)]);
    none(&cameras, vec![(0, p), (1, Point2::new(f64::NAN, 0.0))]);
    none(&turned, vec![(0, p), (1, p)]);
    none(&[sideways(0.0), sideways(1.0)], vec![(0, p), (1, p)]);
}
