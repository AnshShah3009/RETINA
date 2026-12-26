//! Matching by descriptor alone.

use super::ImageFeatures;
use cv_core::{Error, FeatureMatch, Matches, Result};
use rayon::prelude::*;

/// Pair each keypoint with the one of the most similar descriptor, and keep the
/// pairs that choose each other.
///
/// Similarity is the dot product, which for the unit descriptors of
/// [`super::FeatureDetector`] is the cosine of the angle between them. Pairs
/// below `min_similarity` are dropped; XFeat's authors use 0.82, and -1 keeps
/// all. `distance` of a match is the Euclidean distance between the two
/// descriptors, and matches are ordered by query keypoint. For unit descriptors
/// this is what OpenCV's `BFMatcher(NORM_L2, crossCheck=True)` finds.
///
/// ```
/// use cv_core::{KeyPoint, KeyPoints};
/// use cv_dnn::features::{ImageFeatures, match_mutual_nearest};
///
/// let features = |rows: Vec<f32>| {
///     let keypoints = vec![KeyPoint::new(0.0, 0.0); rows.len() / 2];
///     ImageFeatures::new(KeyPoints { keypoints }, rows, 2, (64, 48))
/// };
/// let left = features(vec![1.0, 0.0, 0.0, 1.0])?;
/// let right = features(vec![0.0, 1.0, 0.8, 0.6, 0.6, 0.8])?;
/// let matches = match_mutual_nearest(&left, &right, 0.7)?.matches;
/// let pairs: Vec<_> = matches.iter().map(|m| (m.query_idx, m.train_idx)).collect();
/// assert_eq!(pairs, [(0, 1), (1, 0)]);
/// # Ok::<(), cv_dnn::Error>(())
/// ```
///
/// # Errors
///
/// `DimensionMismatch` when the descriptors have different lengths.
pub fn match_mutual_nearest(
    query: &ImageFeatures,
    train: &ImageFeatures,
    min_similarity: f32,
) -> Result<Matches> {
    let len = query.descriptor_len();
    if len != train.descriptor_len() {
        return Err(Error::DimensionMismatch(format!(
            "descriptors of {len} and {} values cannot be compared",
            train.descriptor_len()
        )));
    }
    let query_rows: Vec<&[f32]> = query.descriptors().chunks_exact(len).collect();
    // Best partner of every query row, and the best query for every train row
    // as far as each thread has seen.
    let empty = || vec![Best::NONE; train.len()];
    let (forward, backward) = query_rows
        .par_iter()
        .enumerate()
        .fold(
            || (Vec::new(), empty()),
            |(mut forward, mut backward), (q, row)| {
                let mut best = Best::NONE;
                let columns = train.descriptors().chunks_exact(len);
                for (t, (column, back)) in columns.zip(&mut backward).enumerate() {
                    let similarity = dot(row, column);
                    best = best.max(Best(similarity, t));
                    *back = back.max(Best(similarity, q));
                }
                forward.push(best);
                (forward, backward)
            },
        )
        .reduce(
            || (Vec::new(), empty()),
            |(mut forward, mut backward), (more, other)| {
                forward.extend(more);
                for (a, b) in backward.iter_mut().zip(other) {
                    *a = a.max(b);
                }
                (forward, backward)
            },
        );

    let matches = forward.iter().enumerate().filter_map(|(q, best)| {
        let &Best(similarity, t) = best;
        let mutual = backward.get(t)?.1 == q;
        (mutual && similarity >= min_similarity).then(|| {
            // Not from the similarity: near 1 that has too few digits left.
            let pairs = query.descriptor(q).iter().zip(train.descriptor(t));
            let squares: f32 = pairs.map(|(a, b)| (a - b) * (a - b)).sum();
            FeatureMatch::new(q as i32, t as i32, squares.sqrt())
        })
    });
    Ok(Matches {
        matches: matches.collect(),
        mask: None,
    })
}

/// The highest similarity so far and where it was found.
#[derive(Clone, Copy)]
struct Best(f32, usize);

impl Best {
    const NONE: Self = Self(f32::NEG_INFINITY, usize::MAX);

    /// The better one. The lower index wins a tie, whatever order the threads
    /// finish in.
    fn max(self, other: Self) -> Self {
        if other.0 > self.0 || (other.0 == self.0 && other.1 < self.1) {
            other
        } else {
            self
        }
    }
}

/// Dot product in eight lanes, which the compiler turns into vector code.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let ((a8, a_tail), (b8, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}
