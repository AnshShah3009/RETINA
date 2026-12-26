//! Approximate nearest neighbour search for binary descriptors
//!
//! FLANN (Fast Library for Approximate Nearest Neighbors) searches binary
//! descriptors with several hierarchical clustering trees; see [`FlannIndex`].

use crate::descriptor::Descriptors;
use cv_core::{FeatureMatch, Matches, hamming_distance};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Index for fast approximate nearest neighbor search under the Hamming distance.
///
/// The index holds several trees over the same points. A node draws
/// `branching_factor` of its points at random as centres and gives every point
/// to the nearest one, until a node has no more points than that. A search
/// follows the nearest centres down to one leaf of every tree. It then continues
/// at the centres it passed by, nearest first over all trees, until it has
/// compared the number of points set by [`FlannIndex::with_checks`]. This is the
/// method of Muja and Lowe, "Fast matching of binary features" (2012), FLANN's
/// index for binary data. The random numbers are seeded, so the results are
/// reproducible.
///
/// Byte values are no use for a split here, unlike in the k-d trees for real
/// vectors: 127 and 128 are neighbours as numbers and differ in all 8 bits.
///
/// An exact copy of the query is always found.
///
/// # Example
///
/// ```
/// use cv_features::{Descriptor, Descriptors, FlannIndex, KeyPoint};
///
/// let descriptors = (0..200u8)
///     .map(|i| Descriptor::new(vec![i, i ^ 0x5a], KeyPoint::new(0.0, 0.0)))
///     .collect();
/// let mut index = FlannIndex::new(8, 4);
/// index.build(&Descriptors { descriptors });
/// assert_eq!(index.search_knn(&[7, 7 ^ 0x5a], 1), [(7, 0)]);
/// ```
pub struct FlannIndex {
    trees: Vec<ClusterTree>,
    points: Points,
    branching_factor: usize,
    num_trees: usize,
    num_checks: usize,
}

/// Descriptors of one length, one after the other.
#[derive(Default)]
struct Points {
    length: usize,
    bytes: Vec<u8>,
    /// The place of each in the list the index was built from.
    ids: Vec<usize>,
}

impl Points {
    fn distance(&self, point: u32, query: &[u8]) -> u32 {
        let start = point as usize * self.length;
        hamming_distance(&self.bytes[start..start + self.length], query)
    }

    fn get(&self, point: u32) -> &[u8] {
        &self.bytes[point as usize * self.length..][..self.length]
    }
}

/// A tree of clusters; node 0 is the root.
struct ClusterTree {
    nodes: Vec<ClusterNode>,
}

enum ClusterNode {
    Leaf(Vec<u32>),
    /// The point at the centre of each child, and the child's node.
    Inner(Vec<(u32, u32)>),
}

/// What one search needs besides the index. Reused between searches.
#[derive(Default)]
struct SearchSpace {
    /// Whether a point was compared, and the list of those that were.
    seen: Vec<bool>,
    compared: Vec<u32>,
    /// Centres passed by: distance, tree, node.
    branches: BinaryHeap<Reverse<(u32, u32, u32)>>,
    /// The nearest points yet, the farthest of them on top.
    best: BinaryHeap<(u32, u32)>,
}

impl FlannIndex {
    /// Create a new FLANN index of `num_trees` trees. `branching_factor` is the
    /// number of children of a node and the largest number of points in a leaf.
    pub fn new(branching_factor: usize, num_trees: usize) -> Self {
        Self {
            trees: Vec::new(),
            points: Points::default(),
            branching_factor: branching_factor.max(2),
            num_trees: num_trees.max(1),
            num_checks: 256,
        }
    }

    /// Set the number of points a search compares before it stops (trade-off
    /// between speed and accuracy, 256 by default).
    ///
    /// It compares more if `k` neighbors need more, or if one leaf of every tree
    /// has more. In a set of up to twice this many points it compares all, which
    /// takes no longer than the trees.
    pub fn with_checks(mut self, num_checks: usize) -> Self {
        self.num_checks = num_checks;
        self
    }

    /// Build the index from descriptors.
    ///
    /// The first one decides on the length. One of another length is a neighbor
    /// of nothing.
    pub fn build(&mut self, descriptors: &Descriptors) {
        let length = descriptors.iter().next().map_or(0, |d| d.data.len());
        let mut points = Points {
            length,
            ..Points::default()
        };
        for (id, d) in descriptors.iter().enumerate() {
            if d.data.len() == length {
                points.bytes.extend_from_slice(&d.data);
                points.ids.push(id);
            }
        }
        self.trees = if self.compares_all(&points) {
            Vec::new()
        } else {
            (0..self.num_trees as u64)
                .into_par_iter()
                .map(|seed| ClusterTree::build(&points, self.branching_factor, seed))
                .collect()
        };
        self.points = points;
    }

    fn compares_all(&self, points: &Points) -> bool {
        points.ids.len() <= self.num_checks.saturating_mul(2)
    }

    /// Search for k nearest neighbors, as pairs of index and distance, nearest
    /// first and the lower index first at the same distance.
    ///
    /// A query whose length differs from the indexed descriptors is not a
    /// neighbor of any of them. Returning them at distance 0 is how a short
    /// query used to match a longer descriptor on the shared prefix alone.
    pub fn search_knn(&self, query: &[u8], k: usize) -> Vec<(usize, u32)> {
        self.search(query, k, &mut SearchSpace::default())
    }

    /// Find approximate nearest neighbors for all query descriptors
    ///
    /// Each query's search only reads the index, so queries run in parallel;
    /// the indexed collect keeps the results in query order.
    pub fn knn_search(&self, queries: &Descriptors, k: usize) -> Vec<Vec<(usize, u32)>> {
        queries
            .descriptors
            .par_iter()
            .map_init(SearchSpace::default, |space, desc| {
                self.search(&desc.data, k, space)
            })
            .collect()
    }

    fn search(&self, query: &[u8], k: usize, space: &mut SearchSpace) -> Vec<(usize, u32)> {
        let count = self.points.ids.len();
        if k == 0 || count == 0 || query.len() != self.points.length {
            return Vec::new();
        }
        space.seen.resize(count, false);
        if self.trees.is_empty() {
            (0..count as u32).for_each(|point| self.compare(point, query, k, space));
        } else {
            for tree in 0..self.trees.len() as u32 {
                self.descend(tree, 0, query, k, space);
            }
            while space.compared.len() < self.num_checks || space.best.len() < k {
                let Some(Reverse((_, tree, node))) = space.branches.pop() else {
                    break;
                };
                self.descend(tree, node, query, k, space);
            }
        }

        for point in space.compared.drain(..) {
            space.seen[point as usize] = false;
        }
        space.branches.clear();
        let mut found: Vec<(u32, u32)> = space.best.drain().collect();
        found.sort_unstable();
        found
            .into_iter()
            .map(|(distance, point)| (self.points.ids[point as usize], distance))
            .collect()
    }

    /// Follow the nearest centres from `node` to a leaf and compare its points.
    fn descend(&self, tree: u32, node: u32, query: &[u8], k: usize, space: &mut SearchSpace) {
        let mut node = node;
        loop {
            match &self.trees[tree as usize].nodes[node as usize] {
                ClusterNode::Leaf(points) => {
                    for &point in points {
                        self.compare(point, query, k, space);
                    }
                    return;
                }
                ClusterNode::Inner(children) => {
                    let mut nearest = (u32::MAX, 0);
                    for &(centre, child) in children {
                        let mut other = (self.points.distance(centre, query), child);
                        // The first of equally near ones, as when the tree was
                        // built: a copy of the query is in that child.
                        if other.0 < nearest.0 {
                            std::mem::swap(&mut nearest, &mut other);
                        }
                        if other.0 < u32::MAX {
                            space.branches.push(Reverse((other.0, tree, other.1)));
                        }
                    }
                    node = nearest.1;
                }
            }
        }
    }

    fn compare(&self, point: u32, query: &[u8], k: usize, space: &mut SearchSpace) {
        if std::mem::replace(&mut space.seen[point as usize], true) {
            return;
        }
        space.compared.push(point);
        let candidate = (self.points.distance(point, query), point);
        if space.best.len() < k {
            space.best.push(candidate);
        } else if let Some(mut farthest) = space.best.peek_mut()
            && candidate < *farthest
        {
            *farthest = candidate;
        }
    }
}

impl ClusterTree {
    fn build(points: &Points, branching_factor: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let all: Vec<u32> = (0..points.ids.len() as u32).collect();
        let mut nodes = vec![ClusterNode::Leaf(all)];
        // Nodes before `at` are final; the others are leaves still to be split.
        let mut at = 0;
        while at < nodes.len() {
            if let ClusterNode::Leaf(members) = &mut nodes[at]
                && members.len() > branching_factor
            {
                let members = std::mem::take(members);
                nodes[at] = match Self::centres(points, &members, branching_factor, &mut rng) {
                    None => ClusterNode::Leaf(members),
                    Some(centres) => {
                        let mut clusters = vec![Vec::new(); centres.len()];
                        for member in members {
                            let member_bytes = points.get(member);
                            let nearest = (0..centres.len())
                                .min_by_key(|&c| points.distance(centres[c], member_bytes));
                            clusters[nearest.unwrap_or(0)].push(member);
                        }
                        let first = nodes.len() as u32;
                        nodes.extend(clusters.into_iter().map(ClusterNode::Leaf));
                        ClusterNode::Inner(centres.into_iter().zip(first..).collect())
                    }
                };
            }
            at += 1;
        }
        Self { nodes }
    }

    /// Up to `count` of `members` with different values, drawn at random, or
    /// `None` if all members are the same.
    fn centres(
        points: &Points,
        members: &[u32],
        count: usize,
        rng: &mut StdRng,
    ) -> Option<Vec<u32>> {
        let mut centres: Vec<u32> = Vec::with_capacity(count);
        for _ in 0..count {
            let drawn = members[rng.random_range(0..members.len())];
            if centres.iter().all(|&c| points.get(c) != points.get(drawn)) {
                centres.push(drawn);
            }
        }
        if centres.len() == 1 {
            // Many copies of one descriptor hide the others from the draw.
            let first = points.get(centres[0]);
            centres.extend(members.iter().find(|&&m| points.get(m) != first));
        }
        (centres.len() > 1).then_some(centres)
    }
}

/// FLANN-based matcher
pub struct FlannMatcher {
    index: FlannIndex,
    ratio_threshold: Option<f32>,
}

impl Default for FlannMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl FlannMatcher {
    /// Create a new `FlannMatcher` with the default index: 4 trees, branching factor 32, 256 checks.
    pub fn new() -> Self {
        Self {
            index: FlannIndex::new(32, 4), // 4 trees, branching factor 32
            ratio_threshold: None,
        }
    }

    /// Enable Lowe's ratio test: discard matches where `best / second_best > threshold`.
    pub fn with_ratio_test(mut self, threshold: f32) -> Self {
        self.ratio_threshold = Some(threshold);
        self
    }

    /// Train the matcher with reference descriptors
    pub fn train(&mut self, train_descriptors: &Descriptors) {
        self.index.build(train_descriptors);
    }

    /// Match query descriptors against trained index
    pub fn match_descriptors(&self, query_descriptors: &Descriptors) -> Matches {
        let mut matches = Matches::new();
        let knn_results = self.index.knn_search(query_descriptors, 2);

        for (query_idx, knn) in knn_results.iter().enumerate() {
            if knn.is_empty() {
                continue;
            }

            let best_match = knn[0];

            // Apply ratio test if enabled
            if let Some(ratio) = self.ratio_threshold
                && knn.len() >= 2
            {
                let second_match = knn[1];
                // Two distances of 0 are fully ambiguous, and `0 / 0` is NaN,
                // which no comparison rejects. `Matcher` has the
                // same rule.
                let ratio_calc = best_match.1 as f32 / second_match.1 as f32;
                if second_match.1 == 0 || ratio_calc > ratio {
                    continue;
                }
            }

            let m = FeatureMatch::new(query_idx as i32, best_match.0 as i32, best_match.1 as f32);
            matches.push(m);
        }

        matches
    }
}

/// Match two sets of descriptors using FLANN
pub fn flann_match(query: &Descriptors, train: &Descriptors, k: usize) -> Vec<Vec<FeatureMatch>> {
    let mut index = FlannIndex::new(32, 4);
    index.build(train);

    let knn_results = index.knn_search(query, k);

    knn_results
        .into_iter()
        .enumerate()
        .map(|(query_idx, neighbors)| {
            neighbors
                .into_iter()
                .map(|(train_idx, distance)| {
                    FeatureMatch::new(query_idx as i32, train_idx as i32, distance as f32)
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::Descriptor;
    use cv_core::KeyPoint;

    fn create_test_descriptors(n: usize) -> Descriptors {
        let mut descs = Descriptors::new();
        for i in 0..n {
            let data: Vec<u8> = (0..32).map(|j| ((i * 7 + j * 3) % 256) as u8).collect();
            descs.push(Descriptor::new(data, KeyPoint::new(i as f64, i as f64)));
        }
        descs
    }

    #[test]
    fn test_flann_index() {
        let train = create_test_descriptors(100);
        let mut index = FlannIndex::new(16, 2);
        index.build(&train);

        // Create a query that's identical to one in the training set
        let query: Vec<u8> = (0..32).map(|j| ((7 + j * 3) % 256) as u8).collect();
        let results = index.search_knn(&query, 3);

        assert!(!results.is_empty(), "Should find nearest neighbors");
        assert_eq!(results.len(), 3, "k-nearest must return exactly k results");
        assert!(
            results.windows(2).all(|w| w[0].1 <= w[1].1),
            "results must come back sorted by distance"
        );
    }

    #[test]
    fn test_search_knn_dedups_across_trees() {
        // All trees index the same points. A neighbor that several of them reach
        // must be returned once, or the k=2 ratio test rejects valid matches.
        let train = create_test_descriptors(64);
        let mut index = FlannIndex::new(8, 4).with_checks(16);
        index.build(&train);

        let query: Vec<u8> = (0..32).map(|j| ((7 + j * 3) % 256) as u8).collect();
        let results = index.search_knn(&query, 4);

        assert!(results.len() >= 2, "expected multiple neighbors");
        let mut indices: Vec<usize> = results.iter().map(|(i, _)| *i).collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(
            indices.len(),
            results.len(),
            "duplicate neighbor indices leaked from the trees"
        );
        // Distances must be non-decreasing.
        for pair in results.windows(2) {
            assert!(pair[0].1 <= pair[1].1);
        }
    }

    #[test]
    fn test_flann_matcher() {
        let train = create_test_descriptors(100);
        let query = create_test_descriptors(20);

        // Use lower ratio threshold and without ratio test
        let mut matcher = FlannMatcher::new();
        matcher.train(&train);

        let matches = matcher.match_descriptors(&query);

        // Just verify the pipeline works - exact match count depends on data
        assert!(
            matches.len() <= query.len(),
            "Should not have more matches than queries"
        );
    }

    /// Two training descriptors equal to the query are the most ambiguous
    /// match there is. `0 / 0` is NaN and `NaN > ratio` is false, so the ratio
    /// test kept it.
    #[test]
    fn ratio_test_rejects_two_exact_copies() {
        let mut train = create_test_descriptors(6);
        train.push(train.descriptors[2].clone());
        let mut matcher = FlannMatcher::new().with_ratio_test(0.8);
        matcher.train(&train);
        let matches = matcher.match_descriptors(&create_test_descriptors(6));
        let queries: Vec<i32> = matches.matches.iter().map(|m| m.query_idx).collect();
        assert_eq!(queries, [0, 1, 3, 4, 5]);
    }

    /// An 8-byte query must not match a 32-byte descriptor that shares its prefix.
    #[test]
    fn mismatched_descriptor_length_is_not_a_neighbor() {
        let train = create_test_descriptors(8);
        let mut index = FlannIndex::new(4, 2);
        index.build(&train);

        let short = vec![0u8; 8];
        assert!(
            index.search_knn(&short, 3).is_empty(),
            "a shorter query was returned as a neighbor"
        );
        assert_eq!(hamming_distance(&short, &[0u8; 32]), u32::MAX);
        assert_eq!(hamming_distance(&[0b1111_0000], &[0b1111_1111]), 4);
    }

    /// 32 copies of `[0, 255]` then one `[0, 0]`: a random centre is nearly
    /// always one of the copies, and one centre does not split a node.
    #[test]
    fn exact_copy_among_many_equal_points_is_found() {
        let mut descs = Descriptors::new();
        for i in 0..32 {
            descs.push(Descriptor::new(vec![0, 255], KeyPoint::new(i as f64, 0.0)));
        }
        descs.push(Descriptor::new(vec![0, 0], KeyPoint::new(32.0, 0.0)));

        let mut index = FlannIndex::new(4, 1).with_checks(4);
        index.build(&descs);
        assert_eq!(index.search_knn(&[0, 0], 1), vec![(32, 0)]);
        assert_eq!(index.search_knn(&[0, 0], 40).len(), 33);
    }

    /// The k-d trees over byte values this replaces compared some 26 points per
    /// tree and missed the copy of every tenth descriptor.
    #[test]
    fn every_descriptor_finds_its_copy() {
        let mut state = 0x5eed_u64;
        let mut descs = Descriptors::new();
        for _ in 0..2000 {
            let data = random_bytes(32, &mut state);
            descs.push(Descriptor::new(data, KeyPoint::new(0.0, 0.0)));
        }
        let mut index = FlannIndex::new(32, 4).with_checks(1);
        index.build(&descs);
        for (i, found) in index.knn_search(&descs, 1).iter().enumerate() {
            assert_eq!(found, &[(i, 0)]);
        }
    }

    /// Views of the same points: each query is a train descriptor with 16 of
    /// its 256 bits changed, and there are two descriptors at about twice that
    /// distance, as in repeated texture.
    #[test]
    fn changed_descriptors_find_their_nearest() {
        let mut state = 0xfade_u64;
        let flip = |data: &[u8], bits: usize, state: &mut u64| {
            let mut data = data.to_vec();
            for at in random_bytes(bits, state) {
                data[at as usize / 8] ^= 1 << (at % 8);
            }
            Descriptor::new(data, KeyPoint::new(0.0, 0.0))
        };
        let (mut train, mut queries) = (Descriptors::new(), Descriptors::new());
        for _ in 0..2000 {
            let base = random_bytes(32, &mut state);
            queries.push(flip(&base, 16, &mut state));
            train.push(flip(&base, 32, &mut state));
            train.push(flip(&base, 0, &mut state));
            train.push(flip(&base, 32, &mut state));
        }
        let mut index = FlannIndex::new(32, 4);
        index.build(&train);
        let found = index.knn_search(&queries, 1);
        let right = found
            .iter()
            .zip(queries.iter())
            .filter(|(f, q)| {
                let nearest = train
                    .iter()
                    .map(|t| hamming_distance(&t.data, &q.data))
                    .min();
                Some(f[0].1) == nearest
            })
            .count();
        assert!(right > 1900, "{right} of 2000");
    }

    fn random_bytes(len: usize, state: &mut u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state as u8
            })
            .collect()
    }

    #[test]
    fn word_hamming_equals_the_byte_wise_count() {
        let mut state = 0x0123_4567_89ab_cdefu64;
        for len in 0..=70 {
            for _ in 0..20 {
                let a = random_bytes(len, &mut state);
                let b = random_bytes(len, &mut state);
                let expect: u32 = a.iter().zip(&b).map(|(x, y)| (x ^ y).count_ones()).sum();
                assert_eq!(hamming_distance(&a, &b), expect, "len {len}");
            }
            let zeros = vec![0u8; len];
            let ones = vec![255u8; len];
            assert_eq!(hamming_distance(&zeros, &ones), 8 * len as u32);
        }
    }

    /// The parallel batch search returns, per query and in query order, what a
    /// serial `search_knn` call returns.
    #[test]
    fn knn_search_equals_per_query_search() {
        let mut state = 0xfeed_beef_u64;
        let mut train = Descriptors::new();
        for i in 0..1400 {
            train.push(Descriptor::new(
                random_bytes(32, &mut state),
                KeyPoint::new(i as f64, 0.0),
            ));
        }
        let mut queries = Descriptors::new();
        for i in 0..300 {
            // Half exact copies of training descriptors, half fresh.
            let data = if i % 2 == 0 {
                train.descriptors[i].data.clone()
            } else {
                random_bytes(32, &mut state)
            };
            queries.push(Descriptor::new(data, KeyPoint::new(i as f64, 1.0)));
        }
        queries.push(Descriptor::new(vec![0u8; 8], KeyPoint::new(0.0, 0.0)));
        let mut index = FlannIndex::new(32, 4);
        index.build(&train);
        for k in [1, 2, 5] {
            let batch = index.knn_search(&queries, k);
            let serial: Vec<_> = queries
                .iter()
                .map(|q| index.search_knn(&q.data, k))
                .collect();
            assert_eq!(batch, serial, "k = {k}");
        }
    }
}
