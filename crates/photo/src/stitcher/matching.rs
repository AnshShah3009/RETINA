//! Which images show the same thing, and how their pixels correspond.

use cv_calib3d::{UsacOptions, estimate_affine_partial_2d, find_homography_usac};
use cv_core::tensor::{CpuTensor, TensorShape};
use cv_core::{Descriptors, Error};
use cv_features::Sift;
use cv_hal::compute::ComputeDevice;
use cv_hal::cpu::CpuBackend;
use cv_imgproc::{Interpolation, resize_rgb};
use image::{GrayImage, RgbImage};
use nalgebra::{DMatrix, DVectorView, Matrix3, Point2};
use rayon::prelude::*;

use super::cameras::Camera;
use super::{StitchMotion, bundle};
use crate::Result;

/// Largest distance of an inlier from its place, in pixels of the images that
/// features are searched in.
pub(super) const THRESHOLD: f64 = 3.0;

/// A match has to be this much better than the next best one.
const RATIO: f32 = 0.75;

/// The same for the matches near a predicted place, which have few rivals.
const RATIO_NEARBY: f32 = 0.9;

/// Largest difference of the descriptors of such a match. Descriptors have a
/// length of 512; those of unrelated features differ by 400 and more.
const DIFFERENCE: f32 = 250.0;

/// Largest ratio between the size of a feature and the predicted one: a little
/// more than one step of the scale space.
const SIZE_RATIO: f64 = 1.4;

/// Fewer matches do not tell a motion from chance.
const FEWEST: usize = 8;

/// Keypoints of one image in pixels of the full image times the common scale,
/// and their descriptors.
pub(super) struct Features {
    points: Vec<Point2<f64>>,
    descriptors: Descriptors,
}

/// Two images that show the same thing.
#[derive(Debug, Clone)]
pub(super) struct Link {
    pub from: usize,
    pub to: usize,
    /// Matches that agree with `transform`.
    pub points: Vec<(Point2<f64>, Point2<f64>)>,
    /// Maps points of `from` onto `to`.
    pub transform: Matrix3<f64>,
}

/// An image with its larger side at most as large as the scale says.
pub(super) fn shrink(image: &RgbImage, scale: f64) -> RgbImage {
    let side = |n: u32| ((f64::from(n) * scale).round() as u32).max(1);
    resize_rgb(
        image,
        side(image.width()),
        side(image.height()),
        Interpolation::Area,
    )
}

/// Finds SIFT features in the image resized by `scale`.
pub(super) fn find_features(image: &RgbImage, scale: f64, limit: usize) -> Result<Features> {
    let small = if scale < 1.0 {
        shrink(image, scale)
    } else {
        image.clone()
    };
    let (w, h) = small.dimensions();
    let gray: GrayImage = image::imageops::grayscale(&small);
    let shape = TensorShape::new(1, h as usize, w as usize);
    let tensor: CpuTensor<u8> = CpuTensor::from_vec(gray.into_raw(), shape)?;
    let cpu = CpuBackend::new()
        .ok_or_else(|| Error::RuntimeError("the CPU backend does not start".into()))?;
    let sift = Sift {
        n_features: limit,
        // Weak features are welcome where strong ones are missing.
        contrast_threshold: 0.01,
        ..Sift::default()
    };
    let (_, descriptors) = sift.detect_and_compute(&ComputeDevice::Cpu(&cpu), &tensor)?;
    let x = f64::from(image.width()) / f64::from(w);
    let y = f64::from(image.height()) / f64::from(h);
    let place = |v: f64, back: f64| ((v + 0.5) * back - 0.5) * scale;
    Ok(Features {
        points: descriptors
            .iter()
            .map(|d| Point2::new(place(d.keypoint.x, x), place(d.keypoint.y, y)))
            .collect(),
        descriptors,
    })
}

/// Matches the images `window` or less apart, all of them for `None`, and
/// returns the pairs that surely overlap, in ascending order.
///
/// Sure is a pair with `confidence` or more by the measure of Brown and Lowe:
/// the number of matches that agree on one motion, divided by the number that
/// would agree by chance.
pub(super) fn link(
    features: &[Features],
    motion: StitchMotion,
    window: Option<usize>,
    confidence: f64,
) -> Vec<Link> {
    let count = features.len();
    let window = window.unwrap_or(count).min(count);
    let pairs: Vec<(usize, usize)> = (0..count)
        .flat_map(|i| (i + 1..count.min(i + window + 1)).map(move |j| (i, j)))
        .collect();
    let link = |&(i, j): &(usize, usize)| link_pair(features, (i, j), motion, confidence);
    pairs.par_iter().filter_map(link).collect()
}

fn link_pair(
    features: &[Features],
    (from, to): (usize, usize),
    motion: StitchMotion,
    confidence: f64,
) -> Option<Link> {
    let (a, b) = (&features[from], &features[to]);
    let points: Vec<(Point2<f64>, Point2<f64>)> =
        mutual_matches(&a.descriptors, &b.descriptors, RATIO)
            .into_iter()
            .map(|(i, j)| (a.points[i], b.points[j]))
            .collect();
    if points.len() < FEWEST {
        return None;
    }
    let (src, dst): (Vec<_>, Vec<_>) = points.iter().copied().unzip();
    let options = UsacOptions::new(THRESHOLD);
    let (transform, mask) = match motion {
        StitchMotion::Rotation => {
            let fit = find_homography_usac(&src, &dst, &options).ok()?;
            let agrees = fit.mask.iter().position(|&agrees| agrees)?;
            // What both cameras see is in front of both, which tells the sign
            // of the matrix. The first pixel can be behind the other camera.
            let depth = (fit.model * src[agrees].to_homogeneous()).z;
            let transform = fit.model * depth.signum();
            // Seen from the same place, no picture is a mirror image.
            (transform.determinant() > 0.0).then_some((transform, fit.mask))?
        }
        StitchMotion::Similarity => {
            let fit = estimate_affine_partial_2d(&src, &dst, &options).ok()?;
            let m = fit.model;
            let full = Matrix3::new(
                m[(0, 0)],
                m[(0, 1)],
                m[(0, 2)],
                m[(1, 0)],
                m[(1, 1)],
                m[(1, 2)],
                0.0,
                0.0,
                1.0,
            );
            (full, fit.mask)
        }
    };
    let agree: Vec<_> = points
        .iter()
        .zip(&mask)
        .filter(|(_, agrees)| **agrees)
        .map(|(p, _)| *p)
        .collect();
    let sure = agree.len() as f64 / (8.0 + 0.3 * points.len() as f64) >= confidence;
    (sure && agree.len() >= FEWEST).then_some(Link {
        from,
        to,
        points: agree,
        transform,
    })
}

/// Pairs of descriptors that are the closest for each other, `ratio` times as
/// far apart as the next best of `b` or closer.
///
/// The same as [`cv_features::matcher::Matcher`] with both checks, but many
/// times faster: the scalar products of all descriptors are a matrix product.
/// They are whole numbers below `2^24`, so `f32` is exact.
fn mutual_matches(a: &Descriptors, b: &Descriptors, ratio: f32) -> Vec<(usize, usize)> {
    // One descriptor per column.
    let matrix = |d: &Descriptors| {
        let length = d.descriptors.first().map_or(0, |d| d.data.len());
        let bytes = d.iter().flat_map(|d| d.data.iter().map(|&v| f32::from(v)));
        DMatrix::from_iterator(length, d.descriptors.len(), bytes)
    };
    let squares = |m: &DMatrix<f32>| -> Vec<f32> {
        let square = |c: DVectorView<f32>| c.iter().map(|v| v * v).sum();
        m.column_iter().map(square).collect()
    };
    let (a, b) = (matrix(a), matrix(b));
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let (a_squares, b_squares) = (squares(&a), squares(&b));
    let rows = a.transpose();
    // Squared distances to the best and the second best.
    let mut best = vec![(f32::INFINITY, usize::MAX, f32::INFINITY); a.ncols()];
    let mut best_back = vec![(f32::INFINITY, usize::MAX); b.ncols()];
    // Not all products at once, which could need a lot of memory.
    for start in (0..a.ncols()).step_by(256) {
        let count = (a.ncols() - start).min(256);
        let products = rows.rows(start, count) * &b;
        for (j, column) in products.column_iter().enumerate() {
            for (k, product) in column.iter().enumerate() {
                let i = start + k;
                let square = a_squares[i] + b_squares[j] - 2.0 * product;
                if square < best_back[j].0 {
                    best_back[j] = (square, i);
                }
                let best = &mut best[i];
                if square < best.0 {
                    *best = (square, j, best.0);
                } else if square < best.2 {
                    best.2 = square;
                }
            }
        }
    }
    let good = |&(i, (least, j, second)): &(usize, (f32, usize, f32))| {
        least < ratio * ratio * second && best_back[j].1 == i
    };
    let pairs = best.into_iter().enumerate().filter(good);
    pairs.map(|(i, (_, j, _))| (i, j)).collect()
}

/// Matches two images whose cameras are known, though not exactly: a feature
/// is only compared with those near its place in the other image. That finds
/// matches among features that look alike, which the first search has to leave
/// out. `known` is the link found before, if there is one; another one has to be
/// sure again, by the number of features where the images overlap.
pub(super) fn link_again(
    features: &[Features],
    (from, to): (usize, usize),
    cameras: &[Camera],
    motion: StitchMotion,
    known: Option<&Link>,
    confidence: f64,
) -> Option<Link> {
    let known_or_none = || known.cloned();
    let [a, b] = [from, to].map(|i| cameras[i].to_world(motion));
    let Some(transform) = b.try_inverse().map(|b| b * a) else {
        return known_or_none();
    };
    let error = known.map_or(0.0, |link| bundle::median_error(link, cameras, motion));
    let radius = (2.0 * THRESHOLD).max(3.0 * error);
    let corner = cameras[to].center * 2.0;
    let (points, overlap) = nearby_matches(
        &features[from],
        &features[to],
        &transform,
        radius,
        [corner.x, corner.y],
    );
    let wanted = match known {
        Some(link) => link.points.len(),
        None => FEWEST.max((confidence * (8.0 + 0.3 * overlap as f64)).ceil() as usize),
    };
    if points.len() < wanted {
        return known_or_none();
    }
    Some(Link {
        from,
        to,
        points,
        transform,
    })
}

/// The pairs of features of two images that are the best for each other within
/// `radius` of the places that `transform` says, and the number of features of
/// `a` whose place is in `b`, which ends at `corner`.
#[allow(clippy::type_complexity)]
fn nearby_matches(
    a: &Features,
    b: &Features,
    transform: &Matrix3<f64>,
    radius: f64,
    corner: [f64; 2],
) -> (Vec<(Point2<f64>, Point2<f64>)>, usize) {
    // The features of `b` from left to right.
    let mut order: Vec<usize> = (0..b.points.len()).collect();
    order.sort_by(|&i, &j| b.points[i].x.total_cmp(&b.points[j].x));
    let area = transform.determinant().abs();
    let mut overlap = 0;
    // For each feature of `b` the best of `a`, and how much they differ.
    let mut best_for: Vec<Option<(f32, usize)>> = vec![None; b.points.len()];
    let mut found = Vec::new();
    for (i, p) in a.points.iter().enumerate() {
        let x = transform * p.to_homogeneous();
        if x.z <= 0.0 {
            continue;
        }
        let place = Point2::new(x.x / x.z, x.y / x.z);
        if (0.0..=corner[0]).contains(&place.x) && (0.0..=corner[1]).contains(&place.y) {
            overlap += 1;
        }
        // How much the map enlarges things here.
        let size = a.descriptors.descriptors[i].keypoint.size * (area / x.z.powi(3)).sqrt();
        let first = order.partition_point(|&j| b.points[j].x < place.x - radius);
        let near = order[first..]
            .iter()
            .take_while(|&&j| b.points[j].x <= place.x + radius);
        let (mut best, mut second) = ((f32::INFINITY, usize::MAX), f32::INFINITY);
        for &j in near {
            let other = &b.descriptors.descriptors[j];
            let ratio = other.keypoint.size / size;
            if (b.points[j] - place).norm() > radius
                || !(1.0 / SIZE_RATIO..=SIZE_RATIO).contains(&ratio)
            {
                continue;
            }
            let off = difference(&a.descriptors.descriptors[i].data, &other.data);
            if best_for[j].is_none_or(|(least, _)| off < least) {
                best_for[j] = Some((off, i));
            }
            if off < best.0 {
                (best, second) = ((off, j), best.0);
            } else {
                second = second.min(off);
            }
        }
        if best.0 <= DIFFERENCE && best.0 < RATIO_NEARBY * second {
            found.push((i, best.1));
        }
    }
    let matches = found
        .into_iter()
        .filter(|&(i, j)| best_for[j].is_some_and(|(_, best)| best == i))
        .map(|(i, j)| (a.points[i], b.points[j]))
        .collect();
    (matches, overlap)
}

/// The Euclidean distance between two descriptors.
fn difference(a: &[u8], b: &[u8]) -> f32 {
    let square = |(a, b): (&u8, &u8)| u32::from(a.abs_diff(*b)).pow(2);
    (a.iter().zip(b).map(square).sum::<u32>() as f32).sqrt()
}

/// The groups of images that `links` connect, each in ascending order.
pub(super) fn components(images: &[usize], links: &[Link]) -> Vec<Vec<usize>> {
    let mut left: Vec<usize> = images.to_vec();
    let mut groups = Vec::new();
    while !left.is_empty() {
        let mut group = vec![left.remove(0)];
        let mut next = 0;
        while next < group.len() {
            let image = group[next];
            next += 1;
            for link in links {
                let other = match (link.from == image, link.to == image) {
                    (true, _) => link.to,
                    (_, true) => link.from,
                    _ => continue,
                };
                if let Some(at) = left.iter().position(|&i| i == other) {
                    group.push(left.remove(at));
                }
            }
        }
        group.sort_unstable();
        groups.push(group);
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use cv_core::{Descriptor, KeyPoint};
    use cv_features::matcher::{MatchType, Matcher};

    #[test]
    fn components_follow_links_in_both_directions() {
        let link = |from, to| Link {
            from,
            to,
            points: Vec::new(),
            transform: Matrix3::identity(),
        };
        let links = [link(0, 4), link(2, 3), link(1, 4)];
        let groups = components(&[0, 1, 2, 3, 4, 5], &links);
        assert_eq!(groups, [vec![0, 1, 4], vec![2, 3], vec![5]]);
    }

    fn random_features(points: &[(f64, f64)], looks: impl Fn(usize) -> usize) -> Features {
        let descriptors = points.iter().enumerate().map(|(i, &(x, y))| {
            let mut state = 77 + looks(i) as u64;
            let data = (0..128).map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 59) as u8 * 2
            });
            let mut keypoint = KeyPoint::new(x, y);
            keypoint.size = 3.0;
            Descriptor::new(data.collect(), keypoint)
        });
        Features {
            points: points.iter().map(|&(x, y)| Point2::new(x, y)).collect(),
            descriptors: Descriptors {
                descriptors: descriptors.collect(),
            },
        }
    }

    #[test]
    fn mutual_matches_are_those_of_the_matcher() {
        // 300 descriptors, and noisy copies of every second one in another order.
        let points = vec![(0.0, 0.0); 300];
        let a = random_features(&points, |i| i % 290).descriptors;
        let mut b = random_features(&points, |i| (i * 7) % 300 + 300 * (i % 2)).descriptors;
        for (i, descriptor) in b.descriptors.iter_mut().enumerate() {
            for (k, v) in descriptor.data.iter_mut().enumerate() {
                *v += ((i * 31 + k * 17) % (1 + i % 60)) as u8;
            }
        }
        let want = Matcher::new(MatchType::BruteForceL2)
            .with_ratio_test(RATIO)
            .with_cross_check()
            .match_descriptors(&a, &b);
        let want: Vec<_> = want
            .matches
            .iter()
            .map(|m| (m.query_idx as usize, m.train_idx as usize))
            .collect();
        assert!((50..150).contains(&want.len()), "{}", want.len());
        assert_eq!(mutual_matches(&a, &b, RATIO), want);
        assert!(mutual_matches(&a, &Descriptors::new(), RATIO).is_empty());
    }

    #[test]
    fn features_that_look_alike_are_told_apart_by_their_place() {
        // A grid of features of which every fifth looks the same.
        let grid = |shift: f64| -> Vec<(f64, f64)> {
            let at = |i: usize| ((i % 10) as f64 * 30.0 + shift, (i / 10) as f64 * 30.0 + 5.0);
            (0..100).map(at).collect()
        };
        let features = [
            random_features(&grid(200.0), |i| i % 5),
            random_features(&grid(0.0), |i| i % 5),
        ];
        let motion = StitchMotion::Similarity;
        assert!(link(&features, motion, None, 1.0).is_empty());

        // The cameras say 198.5 instead of 200 pixels.
        let shift = Matrix3::new_translation(&nalgebra::Vector2::new(198.5, 0.0));
        let cameras = [Matrix3::identity(), shift].map(|matrix| Camera {
            focal: 1.0,
            center: Point2::new(300.0, 300.0),
            matrix,
        });
        let found = link_again(&features, (0, 1), &cameras, motion, None, 1.0).unwrap();
        assert_eq!(found.points.len(), 100);
        for (p, q) in &found.points {
            assert_eq!((p.x - q.x, p.y), (200.0, q.y));
        }

        // Unrelated features at the same places are no matches.
        let other = random_features(&grid(0.0), |i| 1000 + i);
        let features = [random_features(&grid(200.0), |i| i % 5), other];
        assert!(link_again(&features, (0, 1), &cameras, motion, None, 1.0).is_none());
    }
}
