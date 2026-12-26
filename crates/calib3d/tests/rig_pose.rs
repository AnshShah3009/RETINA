//! Pose of a rig on synthetic scenes with a known pose: robust estimates, their
//! refinement, and whether the errors are as large as the noise says.

use cv_calib3d::{
    MountedCamera, PosePrior, PoseRefineOptions, UsacOptions, estimate_rig_motion_usac,
    refine_rig_pose, solve_pnp_refine_lens, solve_pnp_refine_prior, solve_pnp_usac,
    solve_rig_pnp_scale_usac, solve_rig_pnp_usac,
};
use cv_core::{CameraIntrinsics, Distortion, LensModel, Pose, project_point};
use nalgebra::{Matrix3, Matrix6, Point2, Point3, Rotation3, UnitQuaternion, Vector3, Vector6};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, TAU};

fn normal(rng: &mut StdRng) -> f64 {
    let u: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
    (-2.0 * u.ln()).sqrt() * rng.random_range(0.0..TAU).cos()
}

fn intrinsics() -> CameraIntrinsics {
    CameraIntrinsics::new(500.0, 505.0, 320.0, 240.0, 640, 480)
}

fn lens() -> Distortion {
    Distortion::new(-0.2, 0.05, 1e-3, -5e-4, 0.0)
}

/// Four cameras on the sides of a box, 0.6 by 0.6 metres, that look outwards.
fn car() -> Vec<MountedCamera> {
    (0..4)
        .map(|i| {
            let turn = Rotation3::from_euler_angles(0.05, f64::from(i) * FRAC_PI_2, 0.02);
            MountedCamera {
                intrinsics: intrinsics(),
                lens: lens(),
                cam_from_rig: Pose::new(turn.into_inner(), Vector3::new(0.02, -0.1, -0.3)),
            }
        })
        .collect()
}

fn truth() -> Pose {
    let turn = Rotation3::new(Vector3::new(0.2, -0.9, 0.1)).into_inner();
    Pose::new(turn, Vector3::new(1.5, -0.4, 2.0))
}

/// Pixels of a rig, and what they show.
#[derive(Default, Clone)]
struct Scene {
    points: Vec<Point3<f64>>,
    pixels: Vec<Point2<f64>>,
    cameras: Vec<usize>,
    is_outlier: Vec<bool>,
}

impl Scene {
    /// `n` points 2 to 8 metres away, in the cameras in turn, with this noise
    /// in pixels and share of outliers.
    fn new(
        rig: &[MountedCamera],
        pose: &Pose,
        n: usize,
        noise: f64,
        outliers: f64,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut scene = Self::default();
        for i in 0..n {
            let camera = &rig[i % rig.len()];
            let z = rng.random_range(2.0..8.0);
            let (x, y) = (rng.random_range(-0.5..0.5), rng.random_range(-0.4..0.4));
            let seen = Point3::new(x * z, y * z, z);
            let from_world = camera.cam_from_rig.compose(pose);
            let mut pixel =
                project_point(&seen, &camera.intrinsics, None, Some(&camera.lens)).unwrap();
            pixel.x += noise * normal(&mut rng);
            pixel.y += noise * normal(&mut rng);
            let is_outlier = rng.random_range(0.0..1.0) < outliers;
            if is_outlier {
                pixel = Point2::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0));
            }
            scene
                .points
                .push(from_world.inverse().transform_point(&seen));
            scene.pixels.push(pixel);
            scene.cameras.push(i % rig.len());
            scene.is_outlier.push(is_outlier);
        }
        scene
    }

    /// The elements `i` for which `keep` holds.
    fn select(&self, keep: impl Fn(usize) -> bool) -> Self {
        let mut out = Self::default();
        for i in (0..self.points.len()).filter(|&i| keep(i)) {
            out.points.push(self.points[i]);
            out.pixels.push(self.pixels[i]);
            out.cameras.push(self.cameras[i]);
            out.is_outlier.push(self.is_outlier[i]);
        }
        out
    }

    fn refine(
        &self,
        rig: &[MountedCamera],
        options: &PoseRefineOptions,
    ) -> cv_calib3d::RefinedPose {
        refine_rig_pose(
            &truth(),
            &self.points,
            &self.pixels,
            &self.cameras,
            rig,
            options,
        )
        .unwrap()
    }
}

/// The turn from `b` to `a`, and the difference of the positions.
fn difference(a: &Pose, b: &Pose) -> Vector6<f64> {
    let turn = (a.rotation * b.rotation.inverse()).scaled_axis();
    let moved = a.inverse().translation - b.inverse().translation;
    Vector6::new(turn.x, turn.y, turn.z, moved.x, moved.y, moved.z)
}

fn largest(a: &Pose, b: &Pose) -> f64 {
    difference(a, b).amax()
}

#[test]
fn outliers_do_not_hide_the_pose() {
    let rig = car();
    for seed in 0..20 {
        let scene = Scene::new(&rig, &truth(), 200, 0.5, 0.5, seed);
        let fit = solve_rig_pnp_usac(
            &scene.points,
            &scene.pixels,
            &scene.cameras,
            &rig,
            &UsacOptions::new(2.0),
        )
        .unwrap();
        let error = difference(&fit.model, &truth());
        // The standard deviations with 100 inliers are 0.3 mrad and 2 mm.
        assert!(error.fixed_rows::<3>(0).norm() < 2e-3, "{seed}: {error}");
        assert!(error.fixed_rows::<3>(3).norm() < 0.01, "{seed}: {error}");
        let wrong = fit
            .mask
            .iter()
            .zip(&scene.is_outlier)
            .filter(|(m, o)| m == o);
        assert!(wrong.count() <= 3, "{seed}");
        assert_eq!(fit.inliers, fit.mask.iter().filter(|m| **m).count());
    }
}

/// Four points in each of four cameras: no camera alone resists outliers, all
/// together do.
#[test]
fn few_points_per_camera_are_enough() {
    let rig = car();
    for seed in 0..20 {
        let mut scene = Scene::new(&rig, &truth(), 16, 0.0, 0.0, seed);
        for i in [2, 5, 8, 11] {
            scene.pixels[i].x += 60.0;
        }
        let fit = solve_rig_pnp_usac(
            &scene.points,
            &scene.pixels,
            &scene.cameras,
            &rig,
            &UsacOptions::new(1.0),
        )
        .unwrap();
        assert_eq!(fit.inliers, 12, "{seed}");
        assert!(largest(&fit.model, &truth()) < 1e-9, "{seed}");
    }
}

#[test]
fn one_camera_is_central_pnp() {
    let rig = &car()[1..2];
    let scene = Scene::new(rig, &truth(), 120, 0.7, 0.3, 3);
    let options = UsacOptions::new(2.0);
    let of_rig =
        solve_rig_pnp_usac(&scene.points, &scene.pixels, &scene.cameras, rig, &options).unwrap();
    let central = solve_pnp_usac(
        &scene.points,
        &scene.pixels,
        &rig[0].intrinsics,
        &rig[0].lens,
        &options,
    )
    .unwrap();
    assert_eq!(of_rig.mask, central.mask);
    let expected = rig[0].cam_from_rig.inverse().compose(&central.model);
    let error = largest(&of_rig.model, &expected);
    assert!(error < 1e-6, "{error}");
}

/// Of a pose from pixels with noise of one pixel, `d' * information * d` follows
/// the chi-squared distribution with six degrees of freedom: mean 6, variance
/// 12. That is only so if the pose is the least-squares one and the information
/// is right.
#[test]
fn errors_are_as_large_as_the_information_says() {
    let rig = car();
    let trials = 400;
    let (mut mean, mut central) = (0.0, 0.0);
    let mut ratio = 0.0;
    for seed in 0..trials {
        let scene = Scene::new(&rig, &truth(), 80, 1.0, 0.0, seed);
        let fit = scene.refine(&rig, &PoseRefineOptions::default());
        let error = difference(&fit.pose, &truth());
        mean += error.dot(&(fit.information * error)) / trials as f64;
        // The same number of pixels in one camera.
        let single = Scene::new(&rig[..1], &truth(), 80, 1.0, 0.0, seed);
        let fit = single.refine(&rig[..1], &PoseRefineOptions::default());
        let of_one = difference(&fit.pose, &truth());
        central += of_one.dot(&(fit.information * of_one)) / trials as f64;
        ratio += of_one.fixed_rows::<3>(3).norm_squared() / error.fixed_rows::<3>(3).norm_squared();
    }
    // Three standard deviations of the mean are 3 sqrt(12 / 400) = 0.52.
    assert!((mean - 6.0).abs() < 0.55, "{mean}");
    assert!((central - 6.0).abs() < 0.55, "{central}");
    // Views in four directions fix the position better than one does.
    assert!(ratio / trials as f64 > 3.0, "{ratio}");
}

#[test]
fn the_scale_of_a_map_comes_from_the_rig() {
    let rig = car();
    for (seed, scale) in [0.01, 0.3, 1.0, 7.0, 100.0].into_iter().enumerate() {
        let mut scene = Scene::new(&rig, &truth(), 200, 0.3, 0.3, seed as u64);
        // A map in another unit.
        for p in &mut scene.points {
            p.coords /= scale;
        }
        let fit = solve_rig_pnp_scale_usac(
            &scene.points,
            &scene.pixels,
            &scene.cameras,
            &rig,
            &UsacOptions::new(1.5),
        )
        .unwrap();
        let relative = fit.model.scaling() / scale - 1.0;
        assert!(relative.abs() < 0.01, "{scale}: {relative}");
        let pose = Pose::from_quat_translation(
            fit.model.isometry.rotation,
            fit.model.isometry.translation.vector,
        );
        assert!(largest(&pose, &truth()) < 0.03, "{scale}");
        let missed = scene
            .is_outlier
            .iter()
            .zip(&fit.mask)
            .filter(|(o, m)| !**o && !**m);
        assert!(missed.count() <= 3, "{scale}");
    }
}

/// The result of one half of the pixels, as a prior for the other half, is that
/// of all pixels.
#[test]
fn a_prior_stands_for_the_pixels_it_came_from() {
    let rig = car();
    let scene = Scene::new(&rig, &truth(), 200, 1.0, 0.0, 9);
    let options = PoseRefineOptions::default();
    let all = scene.refine(&rig, &options);
    let half = scene.select(|i| i < 100).refine(&rig, &options);
    let rest = scene.select(|i| i >= 100);
    let options = PoseRefineOptions {
        prior: Some(half.as_prior()),
        ..options
    };
    let both = rest.refine(&rig, &options);
    let sigma = all.covariance().unwrap().diagonal().map(f64::sqrt);
    let off = |pose: &Pose| difference(pose, &all.pose).component_div(&sigma).amax();
    // Equal but for the curvature of the projection.
    assert!(off(&both.pose) < 0.02, "{}", off(&both.pose));
    assert!(off(&half.pose) > 0.3, "{}", off(&half.pose));
    let relative = (both.information - all.information).norm() / all.information.norm();
    assert!(relative < 0.01, "{relative}");
}

/// Without pixels the prior is the result, from any start.
#[test]
fn a_prior_alone_is_the_result() {
    let far = Pose::new(
        Rotation3::new(Vector3::new(-0.8, 0.5, 1.4)).into_inner(),
        Vector3::new(-2.0, 3.0, 0.5),
    );
    let mut information = Matrix6::from_diagonal(&Vector6::new(1e4, 2e4, 5e3, 400.0, 100.0, 50.0));
    information[(0, 4)] = 300.0;
    information[(4, 0)] = 300.0;
    let prior = PosePrior {
        pose: truth(),
        information,
    };
    let options = PoseRefineOptions {
        prior: Some(prior),
        ..Default::default()
    };
    let k = intrinsics();
    let fit = solve_pnp_refine_prior(&far, &[], &[], &k, &lens(), &options).unwrap();
    assert!(largest(&fit.pose, &truth()) < 1e-7);
    assert!((fit.information - information).norm() < 1e-4 * information.norm());
    assert!(fit.cost < 1e-10, "{}", fit.cost);
}

/// A position from outside pulls the camera as far as the two uncertainties say.
#[test]
fn a_position_prior_is_balanced_with_the_pixels() {
    let rig = &car()[..1];
    let scene = Scene::new(rig, &Pose::identity(), 60, 1.0, 0.0, 4);
    let refine = |prior| {
        let options = PoseRefineOptions {
            prior,
            ..Default::default()
        };
        solve_pnp_refine_prior(
            &rig[0].cam_from_rig,
            &scene.points,
            &scene.pixels,
            &rig[0].intrinsics,
            &rig[0].lens,
            &options,
        )
        .unwrap()
    };
    let free = refine(None);
    let from = free
        .covariance()
        .unwrap()
        .fixed_view::<3, 3>(3, 3)
        .into_owned();
    let start = free.pose.inverse().translation;
    let given = start + Vector3::new(4e-3, -2e-3, 3e-3);
    let covariance = Matrix3::from_diagonal(&Vector3::new(4e-6, 9e-6, 1.6e-5));
    let fit = refine(PosePrior::from_position(&given, &covariance));
    // The update of a Kalman filter.
    let gain = from * (from + covariance).try_inverse().unwrap();
    let expected = start + gain * (given - start);
    let moved = fit.pose.inverse().translation;
    assert!((moved - start).norm() > 5e-4);
    assert!((moved - expected).norm() < 2e-5, "{}", moved - expected);
}

#[test]
fn a_weight_counts_pixels() {
    let rig = car();
    let scene = Scene::new(&rig, &truth(), 40, 1.0, 0.0, 5);
    let weights: Vec<f64> = (0..40).map(|i| f64::from(i % 4)).collect();
    let options = PoseRefineOptions {
        weights: Some(&weights),
        ..Default::default()
    };
    let weighted = scene.refine(&rig, &options);
    let mut repeated = Scene::default();
    for (i, &w) in weights.iter().enumerate() {
        for _ in 0..w as usize {
            repeated.points.push(scene.points[i]);
            repeated.pixels.push(scene.pixels[i]);
            repeated.cameras.push(scene.cameras[i]);
        }
    }
    let counted = repeated.refine(&rig, &PoseRefineOptions::default());
    assert!(largest(&weighted.pose, &counted.pose) < 1e-9);
    assert!((weighted.cost - counted.cost).abs() < 1e-9 * counted.cost);
}

#[test]
fn the_default_is_plain_refinement() {
    let rig = &car()[..1];
    let scene = Scene::new(rig, &truth(), 50, 1.0, 0.0, 6);
    let (k, lens) = (&rig[0].intrinsics, &rig[0].lens);
    let start = rig[0].cam_from_rig.compose(&truth());
    let options = PoseRefineOptions::default();
    let fit =
        solve_pnp_refine_prior(&start, &scene.points, &scene.pixels, k, lens, &options).unwrap();
    let plain = solve_pnp_refine_lens(&start, &scene.points, &scene.pixels, k, lens, 100).unwrap();
    let error = largest(&fit.pose, &plain);
    assert!(error < 1e-7, "{error}");
}

#[test]
fn the_loss_of_cauchy_limits_outliers() {
    let rig = car();
    let mut scene = Scene::new(&rig, &truth(), 100, 0.2, 0.0, 7);
    for i in (0..100).step_by(10) {
        scene.pixels[i].y += 80.0;
    }
    let plain = scene.refine(&rig, &PoseRefineOptions::default());
    let options = PoseRefineOptions {
        cauchy_scale: Some(1.0),
        ..Default::default()
    };
    let robust = scene.refine(&rig, &options);
    assert!(largest(&plain.pose, &truth()) > 0.05);
    assert!(largest(&robust.pose, &truth()) < 2e-3);
}

/// More points than one thread takes at once.
#[test]
fn the_number_of_threads_changes_nothing() {
    let rig = car();
    let scene = Scene::new(&rig, &truth(), 5000, 1.0, 0.0, 8);
    let with = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| scene.refine(&rig, &PoseRefineOptions::default()))
    };
    let (one, five) = (with(1), with(5));
    assert_eq!(one.pose.matrix(), five.pose.matrix());
    assert_eq!(one.information, five.information);
    assert!(largest(&one.pose, &truth()) < 1e-3);
}

/// Matches of a moving rig: most from a camera to itself, some to the next one.
struct Matches {
    first: Vec<Point2<f64>>,
    second: Vec<Point2<f64>>,
    cameras: [Vec<usize>; 2],
    is_outlier: Vec<bool>,
}

fn matches(
    rig: &[MountedCamera],
    motion: &Pose,
    (n, noise, outliers): (usize, f64, f64),
    seed: u64,
) -> Matches {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Matches {
        first: vec![],
        second: vec![],
        cameras: [vec![], vec![]],
        is_outlier: vec![],
    };
    let project = |camera: &MountedCamera, p: &Point3<f64>| {
        let p = camera.cam_from_rig.transform_point(p);
        (p.z > 0.5)
            .then(|| project_point(&p, &camera.intrinsics, None, Some(&camera.lens)).unwrap())
    };
    let inside = |p: &Point2<f64>| (0.0..640.0).contains(&p.x) && (0.0..480.0).contains(&p.y);
    while out.first.len() < n {
        let at = Point3::from(Vector3::from_fn(|_, _| rng.random_range(-6.0..6.0)));
        let (a, b) = (
            rng.random_range(0..rig.len()),
            rng.random_range(0..rig.len()),
        );
        let first = project(&rig[a], &at).filter(inside);
        let second = project(&rig[b], &motion.transform_point(&at)).filter(inside);
        let (Some(mut first), Some(mut second)) = (first, second) else {
            continue;
        };
        for v in first.coords.iter_mut().chain(second.coords.iter_mut()) {
            *v += noise * normal(&mut rng);
        }
        let is_outlier = rng.random_range(0.0..1.0) < outliers;
        if is_outlier {
            second = Point2::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0));
        }
        out.first.push(first);
        out.second.push(second);
        out.cameras[0].push(a);
        out.cameras[1].push(b);
        out.is_outlier.push(is_outlier);
    }
    out
}

fn estimate_motion(
    rig: &[MountedCamera],
    m: &Matches,
    threshold: f64,
) -> cv_calib3d::UsacResult<Pose> {
    let [first, second] = &m.cameras;
    let options = UsacOptions::new(threshold);
    estimate_rig_motion_usac(&m.first, &m.second, first, second, rig, &options).unwrap()
}

fn motion() -> Pose {
    let turn = Rotation3::new(Vector3::new(0.03, 0.3, -0.05)).into_inner();
    Pose::new(turn, Vector3::new(0.4, -0.05, 0.6))
}

#[test]
fn matches_give_the_motion_with_its_length() {
    let rig = car();
    let exact = estimate_motion(&rig, &matches(&rig, &motion(), (60, 0.0, 0.0), 1), 1.0);
    assert!(largest(&exact.model, &motion()) < 1e-8);
    assert_eq!(exact.inliers, 60);

    // Each case with the median and the 95 % quantile of the errors in position
    // of poselib 2.0.5, `estimate_generalized_relative_pose`, on scenes of this
    // kind in metres.
    for (n, outliers, median, most) in [(400, 0.3, 0.0149, 0.0541), (400, 0.6, 0.0224, 0.0978)] {
        let mut errors: Vec<f64> = (0..100)
            .into_par_iter()
            .map(|seed| {
                let m = matches(&rig, &motion(), (n, 0.5, outliers), seed);
                let fit = estimate_motion(&rig, &m, 1.5);
                let error = difference(&fit.model, &motion());
                error.fixed_rows::<3>(3).norm()
            })
            .collect();
        errors.sort_by(f64::total_cmp);
        assert!(errors[50] < 1.1 * median, "{outliers}: {}", errors[50]);
        assert!(errors[95] < 1.1 * most, "{outliers}: {}", errors[95]);
    }
}

/// A point behind a camera has a pixel by the formula, on the epipolar line of
/// its other pixel, so the distance from that line does not tell it.
#[test]
fn a_point_behind_a_camera_is_no_inlier() {
    let rig = car();
    let mut m = matches(&rig, &motion(), (200, 0.0, 0.0), 2);
    let k = intrinsics();
    for i in (0..200).step_by(4) {
        m.cameras[1][i] = m.cameras[0][i];
        let camera = rig[m.cameras[0][i]].cam_from_rig;
        let seen = Point3::new(0.3 * (i as f64).sin(), 0.2, 2.0 + 0.01 * i as f64);
        let moved = camera.compose(&motion()).compose(&camera.inverse());
        let after = moved.transform_point(&Point3::from(-seen.coords));
        let pixel = |p: &Point3<f64>| {
            let (x, y) = rig[0].lens.distort(p.x / p.z, p.y / p.z);
            Point2::new(k.fx * x + k.cx, k.fy * y + k.cy)
        };
        (m.first[i], m.second[i]) = (pixel(&seen), pixel(&after));
    }
    let fit = estimate_motion(&rig, &m, 1.0);
    assert!(largest(&fit.model, &motion()) < 1e-8);
    assert!((0..200).all(|i| fit.mask[i] == (i % 4 != 0)));
}

/// A map in the coordinates of a country lies thousands of kilometres from its
/// origin. The pose must not lose more than the digits of such numbers do.
#[test]
fn far_from_the_origin_of_the_map() {
    let rig = car();
    let shift = Vector3::new(4.5e5, 5.6e6, 300.0);
    let near = Scene::new(&rig, &truth(), 200, 0.5, 0.3, 11);
    let mut far = near.clone();
    for p in &mut far.points {
        p.coords += shift;
    }
    let options = UsacOptions::new(2.0);
    let solve = |s: &Scene| solve_rig_pnp_usac(&s.points, &s.pixels, &s.cameras, &rig, &options);
    let (a, b) = (solve(&near).unwrap(), solve(&far).unwrap());
    let position = |pose: &Pose| pose.inverse().translation;
    let turn = |a: &Pose, b: &Pose| (a.rotation * b.rotation.inverse()).angle();
    assert_eq!(a.mask, b.mask);
    let moved = position(&b.model) - shift - position(&a.model);
    assert!(moved.norm() < 1e-6, "{moved}");
    assert!(turn(&a.model, &b.model) < 1e-8);
    let scaled = |s: &Scene| {
        solve_rig_pnp_scale_usac(&s.points, &s.pixels, &s.cameras, &rig, &options).unwrap()
    };
    let (a, b) = (scaled(&near), scaled(&far));
    assert_eq!(a.mask, b.mask);
    let moved = b.model * Point3::from(shift) - a.model * Point3::origin();
    assert!(moved.norm() < 1e-6, "{moved}");
    assert!((a.model.scaling() - b.model.scaling()).abs() < 1e-9);

    let refine = |s: &Scene, start: &Pose, shift: &Vector3<f64>| {
        let s = s.select(|i| a.mask[i]);
        let start_position = position(start) + shift;
        let start = Pose::from_quat_translation(start.rotation, -(start.rotation * start_position));
        let prior = PosePrior::from_sigmas(start, 1e-3, 0.01);
        let prior = Some(prior);
        let options = PoseRefineOptions {
            prior,
            ..Default::default()
        };
        refine_rig_pose(&start, &s.points, &s.pixels, &s.cameras, &rig, &options).unwrap()
    };
    let (a, b) = (
        refine(&near, &truth(), &Vector3::zeros()),
        refine(&far, &truth(), &shift),
    );
    let moved = position(&b.pose) - shift - position(&a.pose);
    assert!(moved.norm() < 1e-6, "{moved}");
    assert!((a.information - b.information).norm() < 1e-5 * a.information.norm());

    // A prior alone, there.
    let prior = b.as_prior();
    let options = PoseRefineOptions {
        prior: Some(prior),
        ..Default::default()
    };
    let alone = refine_rig_pose(&b.pose, &[], &[], &[], &rig, &options).unwrap();
    assert!((alone.information - b.information).norm() < 1e-9 * b.information.norm());
}

/// With no steps the refinement only gives the cost, whose differences are a
/// check of the derivatives that does not use them.
#[test]
fn the_cost_has_the_slope_and_the_curvature_of_the_result() {
    let rig = car();
    let moved_by = |pose: &Pose, d: &Vector6<f64>| {
        let turn = UnitQuaternion::new(Vector3::new(d[0], d[1], d[2]));
        let rotation = turn * pose.rotation;
        let position = pose.inverse().translation + Vector3::new(d[3], d[4], d[5]);
        Pose::from_quat_translation(rotation, -(rotation * position))
    };
    let weights: Vec<f64> = (0..40).map(|i| 0.5 + 0.1 * f64::from(i % 7)).collect();
    // Correlated, and 1.5 radians from the truth, so that the derivative of the
    // rotation vector matters.
    let root =
        Matrix6::from_fn(|i, j| ((3 * i + 5 * j) as f64).sin() + f64::from(u8::from(i == j)));
    let far = moved_by(&truth(), &Vector6::new(1.2, -0.7, 0.6, 0.3, -0.2, 0.1));
    let prior = PosePrior {
        pose: far,
        information: root * root.transpose() * 3000.0,
    };
    for noise in [0.0, 1.0] {
        let scene = Scene::new(&rig, &truth(), 40, noise, 0.0, 9);
        // Without noise the prior is the truth as well, and the cost has the
        // curvature that the information says. With noise it need not.
        let prior = Some(if noise == 0.0 {
            PosePrior {
                pose: truth(),
                ..prior
            }
        } else {
            prior
        });
        let options = PoseRefineOptions {
            weights: Some(&weights),
            cauchy_scale: Some(2.0),
            prior,
            max_iterations: 100,
        };
        let found = scene.refine(&rig, &options);
        let cost = |d: &Vector6<f64>| {
            let options = PoseRefineOptions {
                max_iterations: 0,
                ..options
            };
            let pose = moved_by(&found.pose, d);
            let (points, pixels) = (&scene.points, &scene.pixels);
            refine_rig_pose(&pose, points, pixels, &scene.cameras, &rig, &options)
                .unwrap()
                .cost
        };
        let h = 1e-5;
        let step = |i: usize| Vector6::ith(i, h);
        let known = |i: usize| found.information[(i, i)].sqrt();
        for i in 0..6 {
            let slope = (cost(&step(i)) - cost(&-step(i))) / (2.0 * h);
            // In standard deviations.
            assert!(slope.abs() < 1e-3 * known(i), "{noise} {i}: {slope}");
            for j in (0..6).filter(|_| noise == 0.0) {
                let (a, b) = (step(i), step(j));
                let mixed = cost(&(a + b)) - cost(&(a - b)) - cost(&(b - a)) + cost(&-(a + b));
                let error = mixed / (4.0 * h * h) - found.information[(i, j)];
                assert!(error.abs() < 1e-3 * known(i) * known(j), "{i} {j}: {error}");
            }
        }
    }
}

/// Without parallax any translation agrees with the matches of one camera. The
/// result must not be a motion of a million metres.
#[test]
fn a_rig_that_stands_or_turns_on_the_spot() {
    let rig = car();
    let turned = Rotation3::new(Vector3::new(0.0, 0.2, 0.05)).into_inner();
    let center = rig[1].cam_from_rig.inverse().translation;
    let about_a_camera = Pose::new(turned, center - turned * center);
    let about_the_origin = Pose::new(turned, Vector3::zeros());
    // The bounds are for 0.5 pixels of noise, about twice the largest of 200.
    for (name, motion, rotation, position) in [
        ("still", Pose::identity(), 2e-3, 2e-3),
        ("about a camera", about_a_camera, 6e-3, 0.04),
        ("about the origin", about_the_origin, 6e-3, 0.02),
    ] {
        for noise in [0.0, 0.5] {
            (0..40).into_par_iter().for_each(|seed| {
                let m = matches(&rig, &motion, (400, noise, 0.2), seed);
                let fit = estimate_motion(&rig, &m, 1.5);
                let error = difference(&fit.model, &motion);
                let turn = error.fixed_rows::<3>(0).norm();
                let moved = error.fixed_rows::<3>(3).norm();
                let scale = if noise == 0.0 { 1e-2 } else { 1.0 };
                assert!(turn < scale * rotation, "{name} {noise} {seed}: {turn}");
                assert!(moved < scale * position, "{name} {noise} {seed}: {moved}");
                let good = m.is_outlier.iter().filter(|o| !**o).count();
                assert!(fit.inliers as f64 > 0.95 * good as f64, "{name} {seed}");
            });
        }
    }
}

/// The four cameras of the car see different things, so that a straight way has
/// no length.
#[test]
fn a_length_that_no_match_tells_is_an_error() {
    let rig = car();
    let straight = Pose::new(Matrix3::identity(), Vector3::new(0.0, 0.2, 1.3));
    (0..20).into_par_iter().for_each(|seed| {
        let mut m = matches(&rig, &straight, (400, 0.5, 0.2), seed);
        let [first, second] = &m.cameras;
        let options = UsacOptions::new(1.5);
        let fit = estimate_rig_motion_usac(&m.first, &m.second, first, second, &rig, &options);
        assert!(
            matches!(fit, Err(cv_core::Error::AlgorithmError(_))),
            "{seed}"
        );
        // A second camera that looks ahead sees what the first one saw.
        let mut wide = rig.clone();
        wide[1] = wide[0];
        wide[1].cam_from_rig.translation.x -= 0.6;
        m = matches(&wide, &straight, (400, 0.5, 0.2), seed);
        let fit = estimate_motion(&wide, &m, 1.5);
        let error = difference(&fit.model, &straight).fixed_rows::<3>(3).norm();
        assert!(error < 0.05, "{seed}: {error}");
    });
}

/// One wrong point near infinity, as from two nearly parallel rays.
#[test]
fn a_point_far_away_costs_no_digits() {
    let rig = car();
    let mut scene = Scene::new(&rig, &truth(), 60, 0.0, 0.0, 12);
    scene.points[7] = Point3::new(1e15, -2e15, 5e14);
    let options = UsacOptions::new(1.0);
    let (points, pixels, cameras) = (&scene.points, &scene.pixels, &scene.cameras);
    let fit = solve_rig_pnp_usac(points, pixels, cameras, &rig, &options).unwrap();
    assert_eq!(fit.inliers, 59);
    assert!(largest(&fit.model, &truth()) < 1e-9);
    let fit = solve_rig_pnp_scale_usac(points, pixels, cameras, &rig, &options).unwrap();
    assert_eq!(fit.inliers, 59);
    assert!((fit.model.scaling() - 1.0).abs() < 1e-9);
}

#[test]
fn bad_input_is_an_error() {
    let rig = car();
    let s = Scene::new(&rig, &truth(), 12, 0.0, 0.0, 1);
    let options = UsacOptions::new(1.0);
    let solve = |points: &[Point3<f64>], pixels: &[Point2<f64>], cameras: &[usize]| {
        let pose = solve_rig_pnp_usac(points, pixels, cameras, &rig, &options).is_ok();
        let scaled = solve_rig_pnp_scale_usac(points, pixels, cameras, &rig, &options).is_ok();
        assert_eq!(pose, scaled);
        pose
    };
    assert!(solve(&s.points, &s.pixels, &s.cameras));
    assert!(!solve(&s.points[1..], &s.pixels, &s.cameras));
    assert!(!solve(&s.points, &s.pixels, &s.cameras[1..]));
    assert!(!solve(&s.points[..3], &s.pixels[..3], &s.cameras[..3]));
    assert!(!solve(&[], &[], &[]));
    assert!(!solve(&s.points, &s.pixels, &[4; 12]));
    let mut bad = s.pixels.clone();
    bad[2].x = f64::NAN;
    assert!(!solve(&s.points, &bad, &s.cameras));
    let mut bad = s.points.clone();
    bad[2].x = f64::INFINITY;
    assert!(!solve(&bad, &s.pixels, &s.cameras));
    // One camera has no scale.
    let one = solve_rig_pnp_scale_usac(&s.points, &s.pixels, &[2; 12], &rig, &options);
    assert!(one.is_err());

    let refine = |options: PoseRefineOptions, n: usize| {
        let (points, pixels) = (&s.points[..n], &s.pixels[..n]);
        refine_rig_pose(&truth(), points, pixels, &s.cameras[..n], &rig, &options).is_ok()
    };
    let default = PoseRefineOptions::default();
    assert!(refine(default, 12));
    assert!(!refine(default, 2), "two points leave the pose open");
    for weights in [vec![1.0; 11], vec![-1.0; 12], vec![f64::NAN; 12]] {
        let weights = Some(&weights[..]);
        assert!(!refine(PoseRefineOptions { weights, ..default }, 12));
    }
    let cauchy_scale = Some(0.0);
    assert!(!refine(
        PoseRefineOptions {
            cauchy_scale,
            ..default
        },
        12
    ));
    let mut prior = PosePrior::from_sigmas(truth(), 0.1, 0.1);
    prior.information[(1, 1)] = -1.0;
    let prior = Some(prior);
    assert!(!refine(PoseRefineOptions { prior, ..default }, 12));
    let mut prior = PosePrior::from_sigmas(truth(), 0.1, 0.1);
    prior.pose.rotation = UnitQuaternion::new(Vector3::repeat(f64::NAN));
    let options_of = PoseRefineOptions {
        prior: Some(prior),
        ..default
    };
    let (points, pixels) = (&s.points, &s.pixels);
    let fit = refine_rig_pose(&truth(), points, pixels, &s.cameras, &rig, &options_of);
    assert!(matches!(fit, Err(cv_core::Error::InvalidInput(_))));

    let m = matches(&rig, &motion(), (30, 0.0, 0.0), 1);
    let [first, second] = &m.cameras;
    let estimate = |rig: &[MountedCamera], a: &[usize], n: usize| {
        let (p, q) = (&m.first[..n], &m.second[..n]);
        estimate_rig_motion_usac(p, q, a, &second[..n], rig, &options).is_ok()
    };
    assert!(estimate(&rig, first, 30));
    assert!(!estimate(&rig, &first[..6], 6));
    assert!(!estimate(&rig, &first[..20], 30));
    assert!(!estimate(&rig[..2], first, 30));
    let of = &first[0];
    let same = vec![*of; 30];
    let (p, q) = (&m.first, &m.second);
    let one_pair = estimate_rig_motion_usac(p, q, &same, &[(of + 1) % 4; 30], &rig, &options);
    assert!(matches!(one_pair, Err(cv_core::Error::InvalidInput(_))));
    let one_place = vec![rig[0]; 4];
    assert!(!estimate(&one_place, first, 30));
    // Cameras that turn about one point, which their poses give with rounding.
    let mut fan = rig.clone();
    for (i, camera) in fan.iter_mut().enumerate() {
        let turn = Rotation3::new(Vector3::new(0.1, i as f64, 0.3)).into_inner();
        camera.cam_from_rig = Pose::new(turn, -(turn * Vector3::new(1.3, 0.7, -0.4)));
    }
    let (p, q) = (&m.first, &m.second);
    let fit = estimate_rig_motion_usac(p, q, first, second, &fan, &options);
    assert!(matches!(fit, Err(cv_core::Error::InvalidInput(_))));
    let fit = solve_rig_pnp_scale_usac(&s.points, &s.pixels, &s.cameras, &fan, &options);
    assert!(matches!(fit, Err(cv_core::Error::InvalidInput(_))));
}
