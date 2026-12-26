//! The minimal solvers of a rig, on random poses with exact pixels.

use cv_calib3d::{solve_rig_p3p, solve_rig_p4p_scale};
use cv_core::Pose;
use nalgebra::{Point3, Similarity3, UnitQuaternion, Vector3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;

fn vector(rng: &mut StdRng, size: f64) -> Vector3<f64> {
    Vector3::from_fn(|_, _| rng.random_range(-size..size))
}

/// A rotation of any angle, half a turn included.
fn rotation(rng: &mut StdRng) -> UnitQuaternion<f64> {
    let axis = nalgebra::Unit::new_normalize(vector(rng, 1.0) + Vector3::new(1e-3, 0.0, 0.0));
    UnitQuaternion::from_axis_angle(&axis, rng.random_range(-PI..PI))
}

/// Origins and directions of rays, and the points that they hit.
type Rays<const P: usize> = ([Vector3<f64>; P], [Vector3<f64>; P], [Point3<f64>; P]);

/// Rays of a rig with the given distance between its cameras, and what they hit.
fn rays<const P: usize>(rng: &mut StdRng, rig_from_world: &Similarity3<f64>, size: f64) -> Rays<P> {
    let origins = [0; P].map(|_| {
        if size > 0.0 {
            vector(rng, size)
        } else {
            Vector3::zeros()
        }
    });
    let directions = [0; P].map(|_| vector(rng, 1.0).normalize());
    let mut points = [Point3::origin(); P];
    for i in 0..P {
        let on_ray = origins[i] + directions[i] * rng.random_range(2.0..8.0);
        points[i] = rig_from_world.inverse_transform_point(&on_ray.into());
    }
    (origins, directions, points)
}

fn error(a: &Similarity3<f64>, b: &Similarity3<f64>) -> f64 {
    (a.to_homogeneous() - b.to_homogeneous()).amax() / b.scaling()
}

/// The true pose is among the solutions, for cameras from none to four metres
/// apart, and exact.
#[test]
fn three_rays_give_the_pose() {
    for size in [0.0, 1e-3, 0.1, 1.0, 4.0] {
        let mut rng = StdRng::seed_from_u64(1);
        let mut rough = 0;
        let mut solutions = 0;
        for i in 0..5000 {
            let truth =
                Similarity3::from_parts(vector(&mut rng, 5.0).into(), rotation(&mut rng), 1.0);
            let (origins, directions, points) = rays::<3>(&mut rng, &truth, size);
            let found = solve_rig_p3p(&origins, &directions, &points).unwrap();
            solutions += found.len();
            for pose in &found {
                for k in 0..3 {
                    let d = pose.transform_point(&points[k]).coords - origins[k];
                    let angle = d.normalize().cross(&directions[k]).norm();
                    assert!(d.dot(&directions[k]) > 0.0, "{size} {i}: behind the camera");
                    assert!(angle < 1e-6, "{size} {i}: {angle} beside the ray");
                }
            }
            let best = found
                .iter()
                .map(|p| {
                    let p = Similarity3::from_parts(p.translation.into(), p.rotation, 1.0);
                    error(&p, &truth)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(best < 1e-2, "{size} {i}: {best}");
            rough += usize::from(best > 1e-7);
        }
        assert!(rough <= 2, "{size}: {rough} of 5000");
        // poselib 2.0.5 `gp3p` gives as many on scenes of this kind, SOLCOUNT.
        assert!((1.2..1.6).contains(&(solutions as f64 / 5000.0)));
    }
}

#[test]
fn four_rays_give_the_pose_and_the_scale() {
    for size in [0.1, 1.0, 4.0] {
        let mut rng = StdRng::seed_from_u64(2);
        let (mut rough, mut first) = (0, 0);
        for i in 0..5000 {
            let scale = 10f64.powf(rng.random_range(-2.0..2.0));
            let truth =
                Similarity3::from_parts(vector(&mut rng, 5.0).into(), rotation(&mut rng), scale);
            let (origins, directions, points) = rays::<4>(&mut rng, &truth, size);
            let found = solve_rig_p4p_scale(&origins, &directions, &points).unwrap();
            let errors: Vec<f64> = found.iter().map(|s| error(s, &truth)).collect();
            let best = errors.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(best < 1e-2, "{size} {i}: {best}");
            rough += usize::from(best > 1e-6);
            first += usize::from(errors[0] == best);
        }
        assert!(rough <= 2, "{size}: {rough} of 5000");
        assert!(first >= 4990, "{size}: {first} of 5000");
    }
}

/// Points in a plane of the axes and rays along the axes leave many zeros.
#[test]
fn points_and_rays_on_the_axes() {
    let origins = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].map(Vector3::from);
    let directions = [Vector3::z(), Vector3::z(), Vector3::z()];
    let turns = [[0.0; 3], [PI, 0.0, 0.0], [0.0, PI, 0.0]];
    for turn in turns {
        let truth = Pose::from_quat_translation(
            UnitQuaternion::new(Vector3::from(turn)),
            Vector3::new(0.0, 0.0, 2.0),
        );
        // The first ray turned aside: three parallel rays leave the depth open.
        // The points of the two others differ in depth, for with equal depths
        // the solution is a double root.
        let mut directions = directions;
        directions[0] = Vector3::new(0.0, 0.6, 0.8);
        let depths = [2.5, 2.0, 3.0];
        let points = [0, 1, 2].map(|i| {
            truth
                .inverse()
                .transform_point(&(origins[i] + directions[i] * depths[i]).into())
        });
        let found = solve_rig_p3p(&origins, &directions, &points).unwrap();
        let best = found
            .iter()
            .map(|p| (p.matrix() - truth.matrix()).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(best < 1e-7, "{turn:?}: {best}");
    }
}

/// One point that two cameras see gives seven equations for the seven unknowns,
/// so that the pose is one of several.
#[test]
fn four_rays_to_three_points() {
    let truth = Similarity3::new(
        Vector3::new(0.2, 0.1, 3.0),
        Vector3::new(0.1, -0.7, 0.3),
        0.25,
    );
    let [a, b, c] = [[-4.0, 0.0, 1.0], [4.0, 1.0, 0.0], [0.5, 3.0, 2.0]].map(Point3::from);
    let origins = [[0.0; 3], [0.5, 0.0, 0.0], [0.0, 0.3, 0.0], [0.5, 0.0, 0.2]].map(Vector3::from);
    for points in [[a, a, b, c], [b, a, c, b]] {
        let directions = [0, 1, 2, 3].map(|i| (truth * points[i]).coords - origins[i]);
        let found = solve_rig_p4p_scale(&origins, &directions, &points).unwrap();
        let errors = found.iter().map(|s| error(s, &truth));
        let best = errors.fold(f64::INFINITY, f64::min);
        assert!(best < 1e-8, "{best}");
        for (pose, i) in found.iter().flat_map(|s| (0..4).map(move |i| (s, i))) {
            let ray = (pose * points[i]).coords - origins[i];
            assert!(ray.normalize().cross(&directions[i].normalize()).norm() < 1e-8);
        }
    }
    let on_a_line = [a, a, b, a + (b - a) * 0.3];
    let directions = [0, 1, 2, 3].map(|i| (truth * on_a_line[i]).coords - origins[i]);
    assert!(solve_rig_p4p_scale(&origins, &directions, &on_a_line).is_err());
}

#[test]
fn bad_input_is_an_error() {
    let o = [Vector3::zeros(), Vector3::x(), Vector3::y()];
    let d = [Vector3::z(); 3];
    let p = [
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(1.0, 0.0, 1.0),
        Point3::new(0.0, 1.0, 1.0),
    ];
    assert!(solve_rig_p3p(&o, &d, &p).is_ok());
    let line = [0.0, 1.0, 2.0].map(|x| Point3::new(x, x, 1.0));
    assert!(solve_rig_p3p(&o, &d, &line).is_err());
    assert!(solve_rig_p3p(&o, &d, &[p[0]; 3]).is_err());
    assert!(solve_rig_p3p(&o, &[Vector3::zeros(); 3], &p).is_err());
    assert!(solve_rig_p3p(&[o[0], o[1], Vector3::repeat(f64::NAN)], &d, &p).is_err());
    let four = [p[0], p[1], p[2], Point3::new(2.0, 1.0, 3.0)];
    assert!(solve_rig_p4p_scale(&[o[0]; 4], &[d[0]; 4], &four).is_err());
}
