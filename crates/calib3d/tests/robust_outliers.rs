//! What outliers may not do to the robust estimators, on scenes with a known
//! answer.

use cv_calib3d::two_view::{TwoViewConfig, estimate_two_view_geometry};
use cv_calib3d::{
    EssentialSolver, ScoreMethod, UsacOptions, UsacSampling, estimate_affine_2d,
    estimate_affine_3d, estimate_affine_partial_2d, estimate_similarity_3d, find_essential_mat,
    find_essential_mat_ransac, find_essential_mat_usac, find_fundamental_mat,
    find_fundamental_mat_ransac, find_fundamental_mat_usac, find_homography_usac, solve_pnp_usac,
};
use cv_core::{CameraIntrinsics, Distortion};
use nalgebra::{Matrix3, Point2, Point3, Rotation3, Vector3};
use std::time::Duration;

struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        let mut random = Self(seed);
        random.unit();
        random
    }

    /// Between 0 and 1.
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.unit()).cos()
    }

    fn normals(&mut self) -> Vector3<f64> {
        Vector3::from_fn(|_, _| self.normal())
    }

    /// A pixel of a 640x480 image.
    fn pixel(&mut self) -> Point2<f64> {
        Point2::new(self.between(0.0, 640.0), self.between(0.0, 480.0))
    }

    fn noise(&mut self, p: Point2<f64>, sigma: f64) -> Point2<f64> {
        Point2::new(p.x + sigma * self.normal(), p.y + sigma * self.normal())
    }
}

type Points = Vec<Point2<f64>>;

fn homography() -> Matrix3<f64> {
    Matrix3::new(1.1, 0.1, 20.0, -0.05, 0.95, 8.0, 1e-4, 2e-4, 1.0)
}

fn mapped(h: &Matrix3<f64>, p: &Point2<f64>) -> Point2<f64> {
    Point2::from_homogeneous(h * p.to_homogeneous()).unwrap()
}

fn camera() -> CameraIntrinsics {
    CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480)
}

/// The second camera of a scene: `R X + t`.
struct View {
    r: Matrix3<f64>,
    t: Vector3<f64>,
}

impl View {
    /// Turned by some degrees and moved by 0.5.
    fn random(random: &mut Random) -> Self {
        let r = Rotation3::new(random.normals() * 0.08).into_inner();
        let t = random.normals().normalize() * 0.5;
        Self { r, t }
    }

    fn pixels(&self, p: &Vector3<f64>) -> [Point2<f64>; 2] {
        let k = camera().matrix();
        [*p, self.r * p + self.t].map(|p| Point2::from_homogeneous(k * p).unwrap())
    }
}

/// A point 3 to 8 in front of the first camera.
fn scattered(random: &mut Random) -> Vector3<f64> {
    Vector3::new(
        random.between(-2.0, 2.0),
        random.between(-1.5, 1.5),
        random.between(3.0, 8.0),
    )
}

/// Runs `f` on a thread of its own, since a decomposition that got an infinite
/// number never returns.
fn must_terminate<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || send.send(f()));
    receive
        .recv_timeout(Duration::from_secs(60))
        .unwrap_or_else(|_| panic!("{what} did not return"))
}

/// The search used to take the inliers of its first model, which are many
/// because the median error of a bad model is large, as proof that few samples
/// are enough. `cv2.findHomography(a, b, cv2.LMEDS)` solves all of these.
#[test]
fn least_median_keeps_searching_after_a_bad_model() {
    let truth = homography();
    let options = UsacOptions {
        scoring: ScoreMethod::Lmeds,
        ..UsacOptions::default()
    };
    let mut bad = Vec::new();
    for outliers in [20, 60, 90] {
        for seed in 0..20 {
            let mut random = Random::new(seed);
            let a: Points = (0..200).map(|_| random.pixel()).collect();
            let mut b: Points = a.iter().map(|p| mapped(&truth, p)).collect();
            for (i, p) in b.iter_mut().enumerate() {
                if i >= outliers {
                    // Bounded noise, so that no inlier exceeds the robust limit.
                    p.x += random.between(-0.5, 0.5);
                    p.y += random.between(-0.5, 0.5);
                    continue;
                }
                let right = *p;
                while (*p - right).norm() < 10.0 {
                    *p = random.pixel();
                }
            }
            let expected: Vec<bool> = (0..200).map(|i| i >= outliers).collect();
            let fit = find_homography_usac(&a, &b, &options).unwrap();
            let off = a
                .iter()
                .map(|p| (mapped(&fit.model, p) - mapped(&truth, p)).norm())
                .fold(0.0, f64::max);
            if fit.mask != expected || off > 0.6 {
                bad.push(format!(
                    "{outliers} outliers, seed {seed}: {} inliers, off by {off:.2} px",
                    fit.inliers
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{} fits:\n{}", bad.len(), bad.join("\n"));
}

/// Where one wrong match lies is no concern of the others. With one point at
/// `f32::MAX`, `cv2.findHomography(a, b, cv2.RANSAC, 3.)` keeps the other 199.
#[test]
fn one_outlier_may_be_as_far_away_as_it_likes() {
    let truth = homography();
    let mut random = Random::new(4);
    let view = View::random(&mut random);
    let source: Points = (0..200).map(|_| random.pixel()).collect();
    let target: Points = source
        .iter()
        .map(|p| random.noise(mapped(&truth, p), 0.3))
        .collect();
    let pairs: Vec<_> = (0..200)
        .map(|_| {
            let seen = view.pixels(&scattered(&mut random));
            seen.map(|p| random.noise(p, 0.2))
        })
        .collect();
    let options = UsacOptions::new(3.0);
    for far in [1e6, 1e12, 3.4e38, 1e160, f64::MAX] {
        for second in [false, true] {
            let what = format!("{far:e} in the second image: {second}");
            let (mut a, mut b) = (source.clone(), target.clone());
            let spoilt = if second { &mut b } else { &mut a };
            spoilt[7] = Point2::new(far, -far);
            let (fit_a, fit_b) = (a.clone(), b.clone());
            let fit = must_terminate(&what, move || {
                find_homography_usac(&fit_a, &fit_b, &options)
            });
            let fit = fit.unwrap_or_else(|e| panic!("homography, {what}: {e}"));
            assert_eq!((fit.inliers, fit.mask[7]), (199, false), "{what}");
            assert!((mapped(&fit.model, &source[7]) - target[7]).norm() < 1.5);

            let mut a: Points = pairs.iter().map(|p| p[0]).collect();
            let mut b: Points = pairs.iter().map(|p| p[1]).collect();
            let spoilt = if second { &mut b } else { &mut a };
            spoilt[7] = Point2::new(far, -far);
            let fit = must_terminate(&what, move || {
                [
                    find_fundamental_mat_usac(&a, &b, &options),
                    find_essential_mat_usac(&a, &b, &camera(), &options),
                ]
            });
            for (name, fit) in ["fundamental", "essential"].into_iter().zip(fit) {
                let fit = fit.unwrap_or_else(|e| panic!("{name}, {what}: {e}"));
                assert_eq!((fit.inliers, fit.mask[7]), (199, false), "{name}, {what}");
            }
        }
    }
}

/// More than half of the matches in one spot, such as a mark that was seen over
/// and over again, must not cost the others their precision.
/// `cv2.findHomography(a, b, cv2.RANSAC, 3.)` is right within 1 px in the
/// corners of the image for scenes of this kind.
#[test]
fn most_matches_may_be_in_one_spot() {
    let truth = homography();
    let options = UsacOptions::new(3.0);
    for size in [1.0, 1e-2, 1e-4, 1e-6, 0.0] {
        for seed in 0..10 {
            let mut random = Random::new(seed);
            let (mut a, mut b) = (Points::new(), Points::new());
            for i in 0..200 {
                let spot = i < 110;
                let p = if spot {
                    Point2::new(300.0 + size * random.unit(), 200.0 + size * random.unit())
                } else {
                    random.pixel()
                };
                a.push(p);
                let sigma = if spot { 0.2 * size } else { 0.2 };
                b.push(random.noise(mapped(&truth, &p), sigma));
            }
            let fit = find_homography_usac(&a, &b, &options).unwrap();
            for corner in [[0.0, 0.0], [640.0, 0.0], [0.0, 480.0], [640.0, 480.0]] {
                let corner = Point2::from(corner);
                let off = (mapped(&fit.model, &corner) - mapped(&truth, &corner)).norm();
                assert!(off < 1.0, "homography, {size:e}, seed {seed}: {off:.2} px");
            }

            // The same with the epipolar geometry of exact matches.
            let view = View::random(&mut random);
            let mark = scattered(&mut random);
            let (mut a, mut b) = (Points::new(), Points::new());
            for i in 0..200 {
                let p = if i < 110 {
                    mark + random.normals() * (0.01 * size)
                } else {
                    scattered(&mut random)
                };
                let [first, second] = view.pixels(&p);
                a.push(first);
                b.push(second);
            }
            let fit = find_fundamental_mat_usac(&a, &b, &UsacOptions::new(1.0)).unwrap();
            let off = epipolar_error(&fit.model, &view, &mut random);
            assert!(off < 1e-6, "fundamental, {size:e}, seed {seed}: {off:e} px");
        }
    }
}

/// The products of coordinates of 1e155 and more are infinite, and the
/// decompositions behind the solvers do not return then.
#[test]
fn coordinates_whose_products_overflow_do_not_hang() {
    let mut random = Random::new(1);
    let view = View::random(&mut random);
    let space: Vec<Vector3<f64>> = (0..30).map(|_| scattered(&mut random)).collect();
    let a: Points = space.iter().map(|p| view.pixels(p)[0]).collect();
    let b: Points = space.iter().map(|p| view.pixels(p)[1]).collect();
    let space: Vec<Point3<f64>> = space.into_iter().map(Point3::from).collect();
    let options = UsacOptions::new(1.0);

    for far in [1e80, 1e155, 1e200, f64::MAX] {
        let spoil = |points: &Points| {
            let mut points = points.clone();
            points[0] = Point2::new(far, far);
            points[1] = Point2::new(far, 0.9 * far);
            points
        };
        let (a, b) = (spoil(&a), spoil(&b));
        let mut c = space.clone();
        c[0] = Point3::new(far, far, far);
        c[1] = Point3::new(far, 0.9 * far, -far);
        macro_rules! check {
            ($name:literal, $good:expr, |$a:ident, $b:ident, $c:ident| $run:expr) => {
                let what = format!("{} at {far:e}", $name);
                let ($a, $b, $c) = (a.clone(), b.clone(), c.clone());
                let inliers: Option<usize> = must_terminate(&what, move || $run);
                let good: Option<usize> = $good;
                assert!(good.is_none() || inliers == good, "{what}: {inliers:?}");
            };
        }
        let count = |mask: Vec<bool>| Some(mask.into_iter().filter(|m| *m).count());
        check!("essential", Some(28), |a, b, _c| {
            let fit = find_essential_mat_usac(&a, &b, &camera(), &options);
            fit.ok().map(|f| f.inliers)
        });
        check!("fundamental", Some(28), |a, b, _c| {
            let fit = find_fundamental_mat_usac(&a, &b, &options);
            fit.ok().map(|f| f.inliers)
        });
        check!("pose", Some(29), |_a, b, c| {
            let mut c = c;
            // Leave one good point with a bad pixel and one with a good one.
            c[1] = c[2];
            let mut b = b;
            b[1] = b[2];
            let fit = solve_pnp_usac(&c, &b, &camera(), &Distortion::default(), &options);
            fit.ok().map(|f| f.inliers)
        });
        check!("essential RANSAC", Some(28), |a, b, _c| {
            let fit = find_essential_mat_ransac(&a, &b, &camera(), 1.0, 500);
            fit.ok().and_then(|f| count(f.1))
        });
        check!("fundamental RANSAC", Some(28), |a, b, _c| {
            let fit = find_fundamental_mat_ransac(&a, &b, 1.0, 500);
            fit.ok().and_then(|f| count(f.1))
        });
        check!("two views", Some(28), |a, b, _c| {
            let config = TwoViewConfig::default();
            let fit = estimate_two_view_geometry(&a, &b, &camera(), &camera(), &config);
            fit.ok().flatten().and_then(|f| count(f.inliers))
        });
        check!("affine", None, |a, b, _c| {
            estimate_affine_2d(&a, &b, &options).ok().map(|f| f.inliers)
        });
        check!("partial affine", None, |a, b, _c| {
            let fit = estimate_affine_partial_2d(&a, &b, &options);
            fit.ok().map(|f| f.inliers)
        });
        check!("affine 3-D", Some(28), |_a, _b, c| {
            let mut d = c.clone();
            d.iter_mut().skip(2).for_each(|p| p.x += 1.0);
            let fit = estimate_affine_3d(&c, &d, &UsacOptions::new(0.1));
            fit.ok().map(|f| f.inliers.min(28))
        });
        check!("similarity", Some(28), |_a, _b, c| {
            let mut d = c.clone();
            d.iter_mut().skip(2).for_each(|p| p.x += 1.0);
            let fit = estimate_similarity_3d(&c, &d, true, &UsacOptions::new(0.1));
            fit.ok().map(|f| f.inliers.min(28))
        });
        // The estimators without a search cannot leave the points out.
        check!("8 points", None, |a, b, _c| {
            let _ = find_essential_mat(&a, &b, &camera());
            let _ = find_fundamental_mat(&a, &b);
            None
        });
    }
}

#[test]
fn the_five_point_solver_refuses_products_that_overflow() {
    let minimal = [
        [1e200, 1e200],
        [0.0, 0.0],
        [0.1, 0.0],
        [0.0, 0.1],
        [0.2, 0.3],
    ];
    let models = must_terminate("the solver", move || {
        EssentialSolver::estimate_5point(&minimal, &minimal)
    });
    assert!(models.is_err());
}

/// Neighbouring samples need the neighbours of every point.
#[test]
fn neighbour_sampling_copes_with_many_points() {
    let truth = homography();
    let mut random = Random::new(2);
    let a: Points = (0..100_000)
        .map(|_| Point2::from(random.pixel().coords * 6.0))
        .collect();
    let b: Points = a.iter().map(|p| mapped(&truth, p)).collect();
    for sampling in [UsacSampling::Napsac, UsacSampling::ProgressiveNapsac] {
        let options = UsacOptions {
            sampling,
            ..UsacOptions::new(1.0)
        };
        let fit = find_homography_usac(&a, &b, &options).unwrap();
        assert_eq!(fit.inliers, 100_000);
        assert!((fit.model - truth).norm() < 1e-6);
    }
}

/// The median Sampson distance, in pixels, of exact matches all over the scene.
fn epipolar_error(f: &Matrix3<f64>, view: &View, random: &mut Random) -> f64 {
    let mut errors: Vec<f64> = (0..300)
        .map(|_| {
            let [a, b] = view.pixels(&scattered(random)).map(|p| p.to_homogeneous());
            let (second, first) = (f * a, f.tr_mul(&b));
            let norm = second.xy().norm_squared() + first.xy().norm_squared();
            b.dot(&second).abs() / norm.sqrt()
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    errors[errors.len() / 2]
}

/// Counts the scenes, of 60, whose fundamental matrix is off by more than
/// `limit` pixels. A scene has 300 matches with 0.3 px of noise in both images,
/// of which the share `off_plane` does not lie on a slanted wall. The share
/// `outliers` of all matches is wrong.
fn failures_near_a_plane(off_plane: f64, outliers: f64, scoring: ScoreMethod, limit: f64) -> usize {
    let failed = |seed: &u64| {
        let mut random = Random::new(*seed);
        let view = View::random(&mut random);
        let (mut a, mut b) = (Points::new(), Points::new());
        for i in 0..300 {
            let mut p = scattered(&mut random);
            if i as f64 >= off_plane * 300.0 {
                p.z = 5.0 + 0.3 * p.x;
            }
            let [first, second] = view.pixels(&p).map(|p| random.noise(p, 0.3));
            a.push(first);
            let wrong = random.unit() < outliers;
            b.push(if wrong { random.pixel() } else { second });
        }
        let options = UsacOptions {
            scoring,
            ..UsacOptions::new(1.0)
        };
        let fit = find_fundamental_mat_usac(&a, &b, &options).unwrap();
        epipolar_error(&fit.model, &view, &mut random) > limit
    };
    (0..60).filter(failed).count()
}

/// A sample with five points of one plane fits the whole plane and nothing else.
/// On scenes of this kind `cv2.findFundamentalMat(a, b, cv2.USAC_DEFAULT, 1.,
/// .999, 5000)` is off by more than 2 px in 0 of 60 without outliers, and in 11
/// of 60 with 30%; the median error here was 2.5 px then.
#[test]
fn a_wall_does_not_decide_the_fundamental_matrix() {
    for scoring in [ScoreMethod::Msac, ScoreMethod::Magsac] {
        for (off_plane, outliers, most) in [(0.1, 0.0, 0), (0.1, 0.3, 6), (0.2, 0.3, 1)] {
            let failures = failures_near_a_plane(off_plane, outliers, scoring, 2.0);
            assert!(
                failures <= most,
                "{scoring:?}, {off_plane} off the plane, {outliers} outliers: {failures}"
            );
        }
    }
}

/// At 75% outliers only one sample of seven in 16,000 is clean, and there are
/// 5000. `cv2.findFundamentalMat(a, b, cv2.USAC_DEFAULT, 1., .999, 5000)` is off
/// by more than 0.3 px in 1 of 100 such scenes; 69 of 100 were here.
#[test]
fn three_quarters_of_outliers_leave_the_fundamental_matrix() {
    let failed = |seed: &u64| {
        let mut random = Random::new(*seed);
        let view = View::random(&mut random);
        let (mut a, mut b) = (Points::new(), Points::new());
        for i in 0..500 {
            let seen = view.pixels(&scattered(&mut random));
            let [first, second] = seen.map(|p| random.noise(p, 0.3));
            a.push(first);
            b.push(if i < 375 { random.pixel() } else { second });
        }
        let fit = find_fundamental_mat_usac(&a, &b, &UsacOptions::new(1.0)).unwrap();
        epipolar_error(&fit.model, &view, &mut random) > 0.3
    };
    let failures = (0..50).filter(failed).count();
    assert!(failures <= 1, "{failures} of 50");
}

/// `cv2.findHomography(a, b, cv2.USAC_DEFAULT, 3., maxIters=5000,
/// confidence=.999)` fails in 1 of 60 such scenes; 7 of 60 failed here.
#[test]
fn six_of_seven_outliers_leave_the_homography() {
    let truth = homography();
    let failed = |seed: &u64| {
        let mut random = Random::new(*seed);
        let a: Points = (0..500).map(|_| random.pixel()).collect();
        let b: Points = (0..500)
            .map(|i| match i {
                0..425 => random.pixel(),
                _ => random.noise(mapped(&truth, &a[i]), 0.5),
            })
            .collect();
        let Ok(fit) = find_homography_usac(&a, &b, &UsacOptions::new(3.0)) else {
            return true;
        };
        let center = Point2::new(320.0, 240.0);
        (mapped(&fit.model, &center) - mapped(&truth, &center)).norm() > 1.0
    };
    let failures = (0..60).filter(failed).count();
    assert!(failures <= 2, "{failures} of 60");
}
