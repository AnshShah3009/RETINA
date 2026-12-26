//! `estimate_two_view_geometry` on synthetic pairs with a known motion, and
//! `decompose_homography` against `cv2.decomposeHomographyMat` 4.13.

use cv_calib3d::two_view::{
    HomographyMotion, TwoViewConfig, TwoViewGeometry, TwoViewModel, decompose_homography,
    estimate_two_view_geometry, visible_homography_motions,
};
use cv_core::CameraIntrinsics;
use nalgebra::{Matrix3, Point2, Rotation3, Vector3};

struct Lcg(u64);
impl Lcg {
    /// Uniform in [-1, 1).
    fn signed(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    }
    /// Standard normal, near enough: the sum of twelve uniforms.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.signed()).sum::<f64>() / 2.0
    }
}

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)
}

fn angle(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (((a.transpose() * b).trace() - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// Depth of the scene along the ray through a normalised image point.
type Depth = fn(f64, f64, &mut Lcg) -> f64;

/// A slanted wall.
fn wall(x: f64, y: f64, _: &mut Lcg) -> f64 {
    4.0 / (1.0 - 0.45 * x + 0.2 * y)
}
/// Points anywhere between 3 and 7 metres.
fn cloud(_: f64, _: f64, rng: &mut Lcg) -> f64 {
    5.0 + 2.0 * rng.signed()
}

struct Case {
    first: Vec<Point2<f64>>,
    second: Vec<Point2<f64>>,
    is_outlier: Vec<bool>,
}

/// `n` correspondences of a scene, with `noise` pixels on every coordinate and
/// a random second point for `outliers` percent of them.
fn case(
    depth: Depth,
    r: &Matrix3<f64>,
    t: &Vector3<f64>,
    (n, noise, outliers): (usize, f64, usize),
    seed: u64,
) -> Case {
    let mut rng = Lcg(seed);
    let k = camera();
    let mut out = Case {
        first: vec![],
        second: vec![],
        is_outlier: vec![],
    };
    while out.first.len() < n {
        let (x, y) = (0.6 * rng.signed(), 0.45 * rng.signed());
        let p = Vector3::new(x, y, 1.0) * depth(x, y, &mut rng);
        let q = r * p + t;
        let mut project = |v: &Vector3<f64>| {
            Point2::new(
                k.fx * v.x / v.z + k.cx + noise * rng.normal(),
                k.fy * v.y / v.z + k.cy + noise * rng.normal(),
            )
        };
        let (a, mut b) = (project(&p), project(&q));
        if !(0.0..640.0).contains(&b.x) || !(0.0..480.0).contains(&b.y) {
            continue;
        }
        let bad = out.first.len() % 100 < outliers;
        if bad {
            b = Point2::new(320.0 + 320.0 * rng.signed(), 240.0 + 240.0 * rng.signed());
        }
        out.first.push(a);
        out.second.push(b);
        out.is_outlier.push(bad);
    }
    out
}

fn estimate(case: &Case) -> TwoViewGeometry {
    let k = camera();
    estimate_two_view_geometry(&case.first, &case.second, &k, &k, &TwoViewConfig::default())
        .unwrap()
        .expect("a geometry")
}

/// Rotation error and angle between the translation directions, in degrees.
fn pose_error(g: &TwoViewGeometry, r: &Matrix3<f64>, t: &Vector3<f64>) -> (f64, f64) {
    let pose = g.pose.expect("a pose");
    let cos = pose.translation.normalize().dot(&t.normalize());
    (
        angle(&pose.rotation_matrix(), r),
        cos.clamp(-1.0, 1.0).acos().to_degrees(),
    )
}

fn motion() -> (Matrix3<f64>, Vector3<f64>) {
    (
        Rotation3::from_euler_angles(0.03, -0.12, 0.02).into_inner(),
        Vector3::new(0.7, -0.1, 0.15),
    )
}

#[test]
fn a_scattered_scene_is_general_and_its_pose_is_found() {
    let (r, t) = motion();
    for seed in 1..=10 {
        let c = case(cloud, &r, &t, (400, 0.5, 40), seed);
        let g = estimate(&c);
        assert_eq!(g.model, TwoViewModel::General, "seed {seed}");
        let (dr, dt) = pose_error(&g, &r, &t);
        assert!(dr < 0.4 && dt < 2.5, "seed {seed}: {dr} deg, {dt} deg");
        let kept = |outlier: bool| {
            g.inliers
                .iter()
                .zip(&c.is_outlier)
                .filter(|&(&i, &o)| i && o == outlier)
                .count()
        };
        // An outlier can lie on the right epipolar line by chance.
        assert!(kept(false) >= 225, "seed {seed}: {} of 240", kept(false));
        assert!(kept(true) <= 12, "seed {seed}: {} of 160", kept(true));
    }
}

/// A wall and nothing else. The linear 8-point fit has no unique answer here;
/// the pose comes from the homography.
#[test]
fn a_wall_is_planar_and_its_pose_is_found() {
    let (r, t) = motion();
    for seed in 1..=10 {
        let g = estimate(&case(wall, &r, &t, (400, 0.5, 30), seed));
        assert_eq!(g.model, TwoViewModel::Planar, "seed {seed}");
        let (dr, dt) = pose_error(&g, &r, &t);
        assert!(dr < 1.0 && dt < 5.0, "seed {seed}: {dr} deg, {dt} deg");
    }
}

/// A camera that turns has no baseline. An essential matrix still fits every
/// point, with an arbitrary translation.
#[test]
fn turning_on_the_spot_is_a_pure_rotation() {
    let r = Rotation3::from_euler_angles(0.02, -0.2, 0.05).into_inner();
    for depth in [cloud as Depth, wall] {
        for seed in 1..=10 {
            let g = estimate(&case(depth, &r, &Vector3::zeros(), (300, 0.5, 30), seed));
            assert_eq!(g.model, TwoViewModel::PureRotation, "seed {seed}");
            let pose = g.pose.expect("a rotation");
            assert_eq!(pose.translation, Vector3::zeros());
            assert!(angle(&pose.rotation_matrix(), &r) < 0.1, "seed {seed}");
        }
    }
}

/// With a narrow view of a plane both motions keep every point in front of the
/// cameras. A pose would be a coin toss, so there is none.
#[test]
fn an_undecidable_plane_has_no_pose() {
    fn narrow(x: f64, y: f64, _: &mut Lcg) -> f64 {
        // Everything outside a small patch projects out of the image.
        if x.abs() > 0.15 || y.abs() > 0.15 {
            return -1.0;
        }
        4.0 / (1.0 - 0.45 * x + 0.2 * y)
    }
    // Moving towards the wall at an angle.
    let r = Rotation3::from_euler_angles(0.0, 0.1, 0.0).into_inner();
    let t = Vector3::new(0.8, 0.0, 0.9);
    let g = estimate(&case(narrow, &r, &t, (200, 0.3, 0), 5));
    assert_eq!(g.model, TwoViewModel::Planar);
    if let Some(pose) = g.pose {
        panic!("guessed {pose:?}");
    }
}

#[test]
fn unusable_input() {
    let k = camera();
    let config = TwoViewConfig::default();
    let p = |n: usize| vec![Point2::new(1.0, 2.0); n];
    let run =
        |a: &[Point2<f64>], b: &[Point2<f64>]| estimate_two_view_geometry(a, b, &k, &k, &config);
    assert!(run(&[], &[]).unwrap().is_none());
    assert!(run(&p(1), &p(1)).unwrap().is_none());
    assert!(run(&p(14), &p(14)).unwrap().is_none());
    assert!(run(&p(20), &p(19)).is_err());
    // One point repeated: no model, and no panic.
    let _ = run(&p(50), &p(50)).unwrap();
    let mut nan = p(20);
    nan[3].x = f64::NAN;
    assert!(run(&nan, &p(20)).is_err());
    let flat = CameraIntrinsics::new(0.0, 500.0, 320.0, 240.0, 640, 480);
    assert!(estimate_two_view_geometry(&p(20), &p(20), &flat, &k, &config).is_err());

    // Unrelated points.
    let mut rng = Lcg(3);
    let mut random = |n: usize| -> Vec<Point2<f64>> {
        (0..n)
            .map(|_| Point2::new(320.0 + 320.0 * rng.signed(), 240.0 + 240.0 * rng.signed()))
            .collect()
    };
    let g = run(&random(40), &random(40)).unwrap();
    assert!(g.is_none(), "{g:?}");
}

/// No camera sees a point there. As points at infinity they would still lie on epipolar
/// lines, and make the wall look like a scene with depth.
#[test]
fn huge_coordinates_are_outliers() {
    let (r, t) = motion();
    for (depth, model) in [
        (cloud as Depth, TwoViewModel::General),
        (wall, TwoViewModel::Planar),
    ] {
        for huge in [1e6, -1e8, 1e9, 1e30, -1e100, 1e160, 1e300, f64::MAX] {
            let mut case = case(depth, &r, &t, (500, 0.3, 0), 5);
            for (i, p) in case.second[..100].iter_mut().enumerate() {
                if i % 3 != 0 {
                    p.x = huge;
                }
                if i % 3 != 1 {
                    p.y = huge;
                }
            }
            let g = estimate(&case);
            assert_eq!(g.model, model, "{huge}");
            assert_eq!(g.inliers.len(), 500);
            assert!(!g.inliers[..100].contains(&true), "{huge}");
            let kept = g.inliers.iter().filter(|&&inlier| inlier).count();
            assert!(kept > 390, "{huge}: {kept}");
            let (turn, direction) = pose_error(&g, &r, &t);
            assert!(turn < 0.5 && direction < 2.0, "{huge}: {turn} {direction}");
        }
    }
}

#[test]
fn the_result_is_reproducible() {
    let (r, t) = motion();
    let c = case(cloud, &r, &t, (200, 0.5, 40), 9);
    let (a, b) = (estimate(&c), estimate(&c));
    assert_eq!(a.essential, b.essential);
    assert_eq!(a.inliers, b.inliers);
}

/// Where nearly every point has to be an inlier, a few samples show that no motion has
/// enough of them. All that the limits allow used to be drawn, here without an end.
#[test]
fn unrelated_points_are_given_up_early() {
    let mut rng = Lcg(5);
    let mut random = || -> Vec<Point2<f64>> {
        (0..18)
            .map(|_| Point2::new(320.0 + 320.0 * rng.signed(), 240.0 + 240.0 * rng.signed()))
            .collect()
    };
    let config = TwoViewConfig {
        essential_iterations: usize::MAX,
        homography_iterations: usize::MAX,
        ..TwoViewConfig::default()
    };
    let k = camera();
    let found = estimate_two_view_geometry(&random(), &random(), &k, &k, &config).unwrap();
    assert!(found.is_none(), "{found:?}");
}

/// Where all 15 points have to be inliers, one sample without an outlier is certain, but
/// five noisy points often miss the threshold for one of the others. Three samples, which
/// was the limit for a while, find a motion for 176 of these pairs. Samples without a limit
/// find one for 190.
#[test]
fn few_noisy_points_get_more_than_a_few_samples() {
    let r = Rotation3::from_euler_angles(0.05, -0.1, 0.03).into_inner();
    let t = Vector3::new(0.6, 0.1, 0.2);
    let k = camera();
    let k_inv = k.matrix().try_inverse().unwrap();
    let f = k_inv.transpose() * t.cross_matrix() * r * k_inv;
    let within = |(a, b): (&Point2<f64>, &Point2<f64>)| {
        let (a, b) = (a.to_homogeneous(), b.to_homogeneous());
        let (line_b, line_a) = (f * a, f.transpose() * b);
        let gradient = line_a.xy().norm_squared() + line_b.xy().norm_squared();
        b.dot(&line_b).abs() <= 1.5 * gradient.sqrt()
    };
    let (mut right, mut found) = (0, 0);
    for seed in 0..200 {
        let c = case(cloud, &r, &t, (15, 0.5, 0), seed);
        // The true motion has enough inliers.
        if !c.first.iter().zip(&c.second).all(within) {
            continue;
        }
        right += 1;
        let config = TwoViewConfig::default();
        let geometry = estimate_two_view_geometry(&c.first, &c.second, &k, &k, &config).unwrap();
        found += usize::from(geometry.is_some());
    }
    assert_eq!(right, 198);
    assert!(found >= 188, "{found} of {right}");
}

/// `H` is `-2.7 * K (R + t n') K^-1`: the scale and sign of a homography are
/// arbitrary.
#[test]
fn homography_decomposition_matches_opencv() {
    let k = CameraIntrinsics::new(520.0, 505.0, 310.0, 250.0, 640, 480);
    #[rustfmt::skip]
    let h = Matrix3::new(
        -3.1820578019485897, 0.3755151799068563, -157.15810847892095,
        -0.3989871451668198, -2.8450853608392204, 382.31450689680116,
        -0.0012105922980390359, -0.0003498669560155848, -2.5401248922605104,
    );
    // Rotation vector, translation, normal; as cv2 returns them.
    #[rustfmt::skip]
    let expected = [
        [0.12, -0.2, 0.07,
         0.3, -0.1, 0.15,
         0.20628424925176087, -0.3094263738776339, 0.9282791216329149],
        [0.12, -0.2, 0.07,
         -0.3, 0.1, -0.15,
         -0.20628424925176087, 0.3094263738776339, -0.9282791216329149],
        [0.1644582708406796, 0.04671105779013539, 0.15911803449969664,
         0.062323006988527024, -0.14605924074284699, 0.3119014924515928,
         0.8541603705083194, -0.32455301864400826, 0.40629472005202416],
        [0.1644582708406796, 0.04671105779013539, 0.15911803449969664,
         -0.062323006988527024, 0.14605924074284699, -0.3119014924515928,
         -0.8541603705083194, 0.32455301864400826, -0.40629472005202416],
    ];
    let found = decompose_homography(&h, &k).unwrap();
    assert_eq!(found.len(), 4);
    for e in expected {
        let best = found
            .iter()
            .map(|m| {
                let v = Rotation3::from_matrix_unchecked(m.rotation).scaled_axis();
                let all = v.iter().chain(m.translation.iter()).chain(m.normal.iter());
                all.zip(&e).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(best < 1e-9, "{e:?}: {best}");
    }

    // cv2.filterHomographyDecompByVisibleRefpoints of OpenCV 5.1 keeps solutions
    // 0 and 2 for points near the centre, and only 0 for those of the whole image.
    let normals = |[left, top, right, bottom]: [f64; 4]| -> Vec<Vector3<f64>> {
        let points = [[left, top], [right, top], [left, bottom], [right, bottom]].map(Point2::from);
        let visible = visible_homography_motions(&found, &points, &k).unwrap();
        visible.iter().map(|m| m.normal).collect()
    };
    let expected = [0, 2].map(|i: usize| Vector3::from_column_slice(&expected[i][6..]));
    let near = |a: &Vector3<f64>, b: &Vector3<f64>| (a - b).norm() < 1e-9;
    let centre = normals([300.0, 200.0, 400.0, 300.0]);
    assert_eq!(centre.len(), 2);
    assert!(expected.iter().all(|e| centre.iter().any(|n| near(n, e))));
    let whole = normals([0.0, 0.0, 639.0, 479.0]);
    assert!(whole.len() == 1 && near(&whole[0], &expected[0]));
}

/// The determinant of a large one overflows, that of a small one underflows.
#[test]
fn the_scale_of_a_homography_does_not_matter() {
    let k = camera();
    let r = Rotation3::from_euler_angles(0.1, -0.2, 0.3).into_inner();
    let (t, n) = (
        Vector3::new(0.3, -0.1, 0.2),
        Vector3::new(0.2, 0.1, 1.0).normalize(),
    );
    let h = k.matrix() * (r + t * n.transpose()) * k.try_inverse_matrix().unwrap();
    for scale in [
        1.0, -1.0, 1e110, -1e110, 1e200, -1e305, 1e-120, -1e-120, -1e-300,
    ] {
        let solutions = decompose_homography(&(h * scale), &k).unwrap();
        assert_eq!(solutions.len(), 4, "{scale:e}");
        let is_true = |m: &HomographyMotion| {
            (m.rotation - r).norm() < 1e-9
                && (m.translation - t).norm() < 1e-9
                && (m.normal - n).norm() < 1e-9
        };
        assert!(solutions.iter().any(is_true), "{scale:e}: {solutions:?}");
    }
}

#[test]
fn a_rotation_homography_has_one_motion_and_a_bad_one_none() {
    let k = camera();
    let r = Rotation3::from_euler_angles(0.1, 0.2, -0.1).into_inner();
    let h = k.matrix() * r * k.inverse_matrix() * 0.3;
    let found = decompose_homography(&h, &k).unwrap();
    assert_eq!(found.len(), 1);
    assert!((found[0].rotation - r).norm() < 1e-9);
    assert_eq!(found[0].translation, Vector3::zeros());

    assert!(decompose_homography(&Matrix3::zeros(), &k).is_err());
    assert!(decompose_homography(&Matrix3::from_element(f64::NAN), &k).is_err());
}

/// Prints time and accuracy for 1,500 correspondences, ten scenes each. Run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn time_two_view_geometry() {
    let (r, t) = motion();
    for (name, depth) in [("cloud", cloud as Depth), ("wall", wall)] {
        for outliers in [10, 50] {
            let (mut times, mut turns, mut directions) = (vec![], vec![], vec![]);
            for seed in 1..=10 {
                let c = case(depth, &r, &t, (1500, 0.5, outliers), seed);
                let start = std::time::Instant::now();
                let g = estimate(&c);
                times.push(start.elapsed().as_secs_f64() * 1e3);
                let (dr, dt) = pose_error(&g, &r, &t);
                turns.push(dr);
                directions.push(dt);
            }
            for v in [&mut times, &mut turns, &mut directions] {
                v.sort_by(f64::total_cmp);
            }
            println!(
                "{name}, {outliers} % outliers: median {:.1} ms, {:.3} deg, {:.3} deg; worst {:.2} deg, {:.2} deg",
                times[5], turns[5], directions[5], turns[9], directions[9]
            );
        }
    }
}
