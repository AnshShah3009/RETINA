//! Bundle adjustment: all cameras at once, such that every match fits.

use nalgebra::{DMatrix, DVector, Matrix3, Point2, SMatrix, SVector, Vector3};
use rayon::prelude::*;

use super::StitchMotion;
use super::cameras::Camera;
use super::matching::{Link, THRESHOLD};

/// Errors beyond this many pixels count linearly, not squared.
const HUBER: f64 = 2.0;

/// What a point behind a camera costs, in pixels.
const BEHIND: f64 = 1e3;

/// Which numbers of the cameras can change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FreeFocal {
    No,
    One,
    Each,
}

type Matrix8 = SMatrix<f64, 8, 8>;
type Vector8 = SVector<f64, 8>;

/// The squared errors of one link after the robust loss, and its part of the
/// normal equations for the four numbers of both cameras.
struct Terms {
    cost: f64,
    hessian: Matrix8,
    gradient: Vector8,
}

fn huber(error: f64) -> f64 {
    if error <= HUBER {
        error * error
    } else {
        HUBER * (2.0 * error - HUBER)
    }
}

/// How far `q` is from the image of `p` under a map of the plane.
fn miss(map: &Matrix3<f64>, p: &Point2<f64>, q: &Point2<f64>) -> f64 {
    let x = map * p.to_homogeneous();
    if x.z <= 0.0 {
        return BEHIND;
    }
    (x.xy() / x.z - q.coords).norm().min(BEHIND)
}

/// The maps between the two images of a link, there and back.
fn maps(link: &Link, cameras: &[Camera], motion: StitchMotion) -> Option<[Matrix3<f64>; 2]> {
    let [a, b] = [link.from, link.to].map(|i| cameras[i].to_world(motion));
    Some([b.try_inverse()? * a, a.try_inverse()? * b])
}

/// The distances of the matches from their places, there and back.
fn misses<'a>(
    link: &'a Link,
    [there, back]: &'a [Matrix3<f64>; 2],
) -> impl Iterator<Item = f64> + 'a {
    let points = link.points.iter();
    points.flat_map(move |(p, q)| [miss(there, p, q), miss(back, q, p)])
}

fn cost(links: &[Link], cameras: &[Camera], motion: StitchMotion) -> f64 {
    let parts: Vec<f64> = links
        .par_iter()
        .map(|link| match maps(link, cameras, motion) {
            Some(maps) => misses(link, &maps).map(huber).sum(),
            None => f64::INFINITY,
        })
        .collect();
    parts.iter().sum()
}

fn terms(link: &Link, cameras: &[Camera], motion: StitchMotion) -> Option<Terms> {
    let (a, b) = (&cameras[link.from], &cameras[link.to]);
    let mut out = Terms {
        cost: 0.0,
        hessian: Matrix8::zeros(),
        gradient: Vector8::zeros(),
    };
    // Points of `a` seen in `b`, then the other way around.
    for (source, target, first, second) in [(a, b, 0, 4), (b, a, 4, 0)] {
        let forward = source.to_world(motion);
        let inverse = target.to_world(motion).try_inverse()?;
        let map = inverse * forward;
        let by_source = source.derivatives(motion).map(|d| inverse * d);
        // The derivative of an inverse is -W dM W.
        let by_target = target.derivatives(motion).map(|d| -(inverse * d * map));
        for (p, q) in &link.points {
            let (p, q) = if first == 0 { (p, q) } else { (q, p) };
            let p = p.to_homogeneous();
            let x: Vector3<f64> = map * p;
            if x.z <= 0.0 {
                out.cost += huber(BEHIND);
                continue;
            }
            let place = x.xy() / x.z;
            let error = place - q.coords;
            let size = error.norm();
            out.cost += huber(size.min(BEHIND));
            if size >= BEHIND {
                continue;
            }
            let weight = if size <= HUBER { 1.0 } else { HUBER / size };
            let mut slope = SMatrix::<f64, 2, 8>::zeros();
            for (start, derivatives) in [(first, &by_source), (second, &by_target)] {
                for (k, d) in derivatives.iter().enumerate() {
                    let d = d * p;
                    slope.set_column(start + k, &((d.xy() - place * d.z) / x.z));
                }
            }
            out.hessian += weight * slope.transpose() * slope;
            out.gradient += weight * slope.transpose() * error;
        }
    }
    Some(out)
}

/// Where the four numbers of every camera are in the vector of unknowns.
fn unknowns(
    images: &[usize],
    root: usize,
    count: usize,
    motion: StitchMotion,
    focal: FreeFocal,
) -> (Vec<[Option<usize>; 4]>, usize) {
    let mut places = vec![[None; 4]; count];
    let mut next = 0;
    let mut take = || {
        next += 1;
        Some(next - 1)
    };
    if motion == StitchMotion::Rotation && focal == FreeFocal::One {
        let shared = take();
        images.iter().for_each(|&i| places[i][0] = shared);
    }
    for &i in images {
        if motion == StitchMotion::Similarity {
            if i != root {
                places[i] = [take(), take(), take(), take()];
            }
            continue;
        }
        if focal == FreeFocal::Each {
            places[i][0] = take();
        }
        if i != root {
            places[i][1..].fill_with(&mut take);
        }
    }
    (places, next)
}

/// Moves the cameras of `images` until the matches of `links` fit best, in the
/// sense of Huber, with the Levenberg-Marquardt method. The root stays where
/// it is. Returns the final cost.
pub(super) fn adjust(
    images: &[usize],
    root: usize,
    links: &[Link],
    cameras: &mut [Camera],
    motion: StitchMotion,
    focal: FreeFocal,
) -> f64 {
    let (places, size) = unknowns(images, root, cameras.len(), motion, focal);
    let mut best = cost(links, cameras, motion);
    let mut damping = 1e-3;
    for _ in 0..100 {
        let parts: Option<Vec<Terms>> = links
            .par_iter()
            .map(|link| terms(link, cameras, motion))
            .collect();
        let Some(parts) = parts else { break };
        let mut hessian = DMatrix::<f64>::zeros(size, size);
        let mut gradient = DVector::<f64>::zeros(size);
        for (link, part) in links.iter().zip(&parts) {
            let all = [places[link.from], places[link.to]].concat();
            for (r, at) in all.iter().enumerate() {
                let Some(at) = *at else { continue };
                gradient[at] += part.gradient[r];
                for (c, other) in all.iter().enumerate() {
                    if let Some(other) = *other {
                        hessian[(at, other)] += part.hessian[(r, c)];
                    }
                }
            }
        }
        // Raise the damping until a step helps.
        let mut gain = 0.0;
        while damping < 1e12 {
            let mut damped = hessian.clone();
            for i in 0..size {
                damped[(i, i)] += damping * hessian[(i, i)] + 1e-9;
            }
            let step = damped.cholesky().map(|c| c.solve(&-&gradient));
            if let Some(step) = step {
                let moved: Vec<Camera> = cameras
                    .iter()
                    .zip(&places)
                    .map(|(camera, places)| {
                        camera.moved(motion, places.map(|at| at.map_or(0.0, |at| step[at])))
                    })
                    .collect();
                let new = cost(links, &moved, motion);
                if new < best {
                    gain = (best - new) / best;
                    best = new;
                    cameras.clone_from_slice(&moved);
                    damping = (damping * 0.1).max(1e-12);
                    break;
                }
            }
            damping *= 10.0;
        }
        if gain < 1e-10 {
            break;
        }
    }
    best
}

/// The links without the matches that the cameras contradict. The robust loss
/// limits the pull of a wrong match, but many that are wrong in the same way
/// still shift the result. Within `tolerance` pixels a match is never wrong.
pub(super) fn without_outliers(
    links: &[Link],
    cameras: &[Camera],
    motion: StitchMotion,
    tolerance: f64,
) -> Vec<Link> {
    let clean = |link: &Link| {
        // Where a camera moved or a lens bends lines, all matches are off.
        let limit = tolerance.max(3.0 * median_error(link, cameras, motion));
        let mut link = link.clone();
        if let Some([there, _]) = maps(&link, cameras, motion) {
            link.points.retain(|(p, q)| miss(&there, p, q) <= limit);
        }
        link
    };
    links.iter().map(clean).collect()
}

/// The median distance of the matches of a link from their places.
pub(super) fn median_error(link: &Link, cameras: &[Camera], motion: StitchMotion) -> f64 {
    let Some(maps) = maps(link, cameras, motion) else {
        return f64::INFINITY;
    };
    let mut errors: Vec<f64> = misses(link, &maps).collect();
    if errors.is_empty() {
        return 0.0;
    }
    let middle = errors.len() / 2;
    *errors.select_nth_unstable_by(middle, f64::total_cmp).1
}

/// The root of the mean squared distance of the matches, but for outliers.
pub(super) fn rms_error(links: &[Link], cameras: &[Camera], motion: StitchMotion) -> f64 {
    let (mut sum, mut count) = (0.0, 0);
    for link in &without_outliers(links, cameras, motion, THRESHOLD) {
        let Some(maps) = maps(link, cameras, motion) else {
            continue;
        };
        for error in misses(link, &maps) {
            sum += error * error;
            count += 1;
        }
    }
    (sum / f64::from(count.max(1))).sqrt()
}

#[cfg(test)]
mod tests {
    use super::super::cameras::tests::{camera, perfect_links, turn};
    use super::*;

    #[test]
    fn rotations_and_focal_lengths_converge_from_a_bad_start() {
        let motion = StitchMotion::Rotation;
        let views = [
            (0.0, 0.0, 0.0),
            (0.3, 0.1, 0.05),
            (0.6, 0.0, -0.1),
            (0.3, 0.4, 0.0),
        ];
        let focal = [800.0, 800.0, 900.0, 700.0];
        let truth: Vec<Camera> = views
            .iter()
            .zip(focal)
            .map(|(&(yaw, pitch, roll), focal)| camera(focal, turn(yaw, pitch, roll)))
            .collect();
        let mut links = perfect_links(&truth, motion);
        assert_eq!(links.len(), 6);
        // Every tenth match is wrong by a lot.
        for (_, q) in links
            .iter_mut()
            .flat_map(|l| l.points.iter_mut().step_by(10))
        {
            q.x += 40.0;
        }
        let mut found: Vec<Camera> = views
            .iter()
            .enumerate()
            .map(|(i, &(yaw, pitch, roll))| {
                let off = if i == 0 { 0.0 } else { 0.08 };
                camera(1000.0, turn(yaw + off, pitch - off, roll + off))
            })
            .collect();
        let mut adjust = |links: &[Link]| {
            let images = [0, 1, 2, 3];
            adjust(&images, 0, links, &mut found, motion, FreeFocal::Each);
            without_outliers(links, &found, motion, 2.0 * THRESHOLD)
        };
        let clean = adjust(&links);
        adjust(&clean);
        for (found, truth) in found.iter().zip(&truth) {
            assert!((found.focal - truth.focal).abs() < 1e-6, "{}", found.focal);
            let off = (found.matrix - truth.matrix).norm();
            assert!(off < 1e-6, "{off}");
        }
    }

    #[test]
    fn the_gradient_is_the_slope_of_the_cost() {
        let scan = Matrix3::new(1.02, -0.1, 300.0, 0.1, 1.02, 20.0, 0.0, 0.0, 1.0);
        for (motion, cameras) in [
            (
                StitchMotion::Rotation,
                [
                    camera(700.0, turn(0.0, 0.1, 0.05)),
                    camera(800.0, turn(0.3, -0.05, -0.1)),
                ],
            ),
            (
                StitchMotion::Similarity,
                [camera(1.0, Matrix3::identity()), camera(1.0, scan)],
            ),
        ] {
            let mut links = perfect_links(&cameras, motion);
            // Small and large errors, for both parts of the robust loss.
            for (i, (_, q)) in links[0].points.iter_mut().enumerate() {
                q.x += [0.5, -7.0, 0.3][i % 3];
                q.y -= [0.2, 3.0, -40.0][i % 3];
            }
            // The terms leave out the factor 2 of a square.
            let gradient = 2.0 * terms(&links[0], &cameras, motion).unwrap().gradient;
            for k in 0..8 {
                let at = |size: f64| {
                    let mut moved = cameras.clone();
                    let mut step = [0.0; 4];
                    step[k % 4] = size;
                    moved[k / 4] = cameras[k / 4].moved(motion, step);
                    cost(&links, &moved, motion)
                };
                let slope = (at(1e-6) - at(-1e-6)) / 2e-6;
                let off = (slope - gradient[k]).abs();
                assert!(
                    off < 1e-5 * gradient.amax(),
                    "{motion:?} {k}: {slope} {gradient}"
                );
            }
        }
    }

    #[test]
    fn exact_matches_have_an_exact_solution() {
        let motion = StitchMotion::Rotation;
        let truth: Vec<Camera> = (0..5)
            .map(|i| camera(650.0, turn(0.3 * f64::from(i), 0.0, 0.0)))
            .collect();
        let links = perfect_links(&truth, motion);
        let mut found: Vec<Camera> = truth.iter().map(|c| camera(600.0, c.matrix)).collect();
        let left = adjust(
            &[0, 1, 2, 3, 4],
            0,
            &links,
            &mut found,
            motion,
            FreeFocal::One,
        );
        assert!(left < 1e-9, "{left}");
        assert!(found.iter().all(|c| (c.focal - 650.0).abs() < 1e-6));
        assert!(rms_error(&links, &found, motion) < 1e-6);
        // A given length stays.
        let mut fixed: Vec<Camera> = truth.iter().map(|c| camera(600.0, c.matrix)).collect();
        adjust(
            &[0, 1, 2, 3, 4],
            0,
            &links,
            &mut fixed,
            motion,
            FreeFocal::No,
        );
        assert!(fixed.iter().all(|c| c.focal == 600.0));
    }

    #[test]
    fn similarities_converge_and_do_not_shrink() {
        let motion = StitchMotion::Similarity;
        let scan = |a: f64, b: f64, x: f64, y: f64| {
            camera(1.0, Matrix3::new(a, -b, x, b, a, y, 0.0, 0.0, 1.0))
        };
        let truth = [
            scan(1.0, 0.0, 0.0, 0.0),
            scan(1.02, 0.1, 300.0, 20.0),
            scan(0.97, -0.05, 100.0, 250.0),
        ];
        let links = perfect_links(&truth, motion);
        let mut found = [
            truth[0].clone(),
            scan(1.1, 0.0, 280.0, 0.0),
            scan(1.0, 0.0, 120.0, 230.0),
        ];
        adjust(&[0, 1, 2], 0, &links, &mut found, motion, FreeFocal::No);
        for (found, truth) in found.iter().zip(&truth) {
            assert!((found.matrix - truth.matrix).norm() < 1e-6);
        }
    }

    #[test]
    fn the_rms_error_counts_large_errors_too() {
        let motion = StitchMotion::Similarity;
        let cameras = vec![camera(1.0, Matrix3::identity()); 2];
        // Each match is off by 5 pixels, in another direction every time, and
        // one in ten is wrong.
        let points = (0..100).map(|i| {
            let (sin, cos) = f64::from(i).sin_cos();
            let size = if i % 10 == 0 { 200.0 } else { 5.0 };
            let p = Point2::new(f64::from(i % 7) * 20.0, f64::from(i));
            (p, Point2::new(p.x + size * cos, p.y + size * sin))
        });
        let link = Link {
            from: 0,
            to: 1,
            points: points.collect(),
            transform: Matrix3::identity(),
        };
        let error = rms_error(&[link], &cameras, motion);
        assert!((error - 5.0).abs() < 1e-9, "{error}");
    }
}
