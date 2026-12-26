//! Spatial data structures and distance computations.
//!
//! Provides a KD-tree for efficient nearest-neighbor queries and pairwise
//! distance functions (`cdist`, `pdist`) with multiple distance metrics.
//!
//! # Example
//!
//! ```rust
//! use cv_math::spatial::{KDTree, cdist, DistanceMetric};
//!
//! let points = vec![
//!     vec![0.0, 0.0],
//!     vec![1.0, 0.0],
//!     vec![0.0, 1.0],
//! ];
//! let tree = KDTree::new(&points).unwrap();
//!
//! // 2 nearest neighbors of (0.1, 0.1)
//! let neighbors = tree.query(&[0.1, 0.1], 2);
//! assert_eq!(neighbors[0].0, 0); // closest is origin
//! ```

use nalgebra::DMatrix;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

// ---------------------------------------------------------------------------
// Distance metrics
// ---------------------------------------------------------------------------

/// Distance metric for spatial queries.
#[derive(Debug, Clone, Copy)]
pub enum DistanceMetric {
    /// L2 (Euclidean) distance.
    Euclidean,
    /// L1 (Manhattan / city-block) distance.
    Manhattan,
    /// L-infinity (Chebyshev) distance.
    Chebyshev,
    /// Lp (Minkowski) distance with exponent p.
    Minkowski(f64),
}

/// Compute the distance between two points using the given metric.
///
/// Both points must have the same dimension.
///
/// ```text
/// debug_assert_eq!(a.len(), b.len());
/// ```
///
/// `cdist` and `pdist` return a matrix, and their callers do not handle a
/// `Result`. Debug builds assert the lengths (`debug_assert_eq`); the
/// arithmetic below runs only when they match. Otherwise nothing is computed
/// and the result is `NaN`. Zipping used to drop the tail, so
/// `cdist([[0, 0, 5]], [[0, 0]])` returned `0` even though that leftover
/// coordinate has Euclidean length 5.
fn distance(a: &[f64], b: &[f64], metric: DistanceMetric) -> f64 {
    debug_assert_eq!(
        a.len(),
        b.len(),
        "distance: refusing to drop coordinates (lengths {} and {})",
        a.len(),
        b.len()
    );
    if a.len() != b.len() {
        return f64::NAN;
    }
    match metric {
        DistanceMetric::Euclidean => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt(),
        DistanceMetric::Manhattan => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f64>(),
        DistanceMetric::Chebyshev => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max),
        DistanceMetric::Minkowski(p) => {
            // The p -> infinity limit is the Chebyshev distance. Evaluating
            // the formula literally would compute `inf^0`, which is `1`, so
            // any pair with a nonzero difference would report 1 instead of
            // the largest coordinate difference.
            if p == f64::INFINITY {
                return a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f64, f64::max);
            }
            let s: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs().powf(p))
                .sum();
            s.powf(1.0 / p)
        }
    }
}

/// Compute pairwise distances between two sets of points.
///
/// Returns an `m x n` matrix where `D[i,j] = distance(xa[i], xb[j])`.
/// A pair whose dimensions differ is `NaN` — coordinates are not dropped.
pub fn cdist(xa: &[Vec<f64>], xb: &[Vec<f64>], metric: DistanceMetric) -> DMatrix<f64> {
    let m = xa.len();
    let n = xb.len();
    DMatrix::from_fn(m, n, |i, j| distance(&xa[i], &xb[j], metric))
}

/// Compute condensed pairwise distances within a single set of points.
///
/// Returns a vector of `n*(n-1)/2` distances corresponding to the upper
/// triangle of the full distance matrix, in row-major order:
/// `[(0,1), (0,2), ..., (0,n-1), (1,2), ..., (n-2,n-1)]`.
/// A pair whose dimensions differ contributes `NaN` rather than a truncated
/// distance.
pub fn pdist(x: &[Vec<f64>], metric: DistanceMetric) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return Vec::new();
    }
    let mut result = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            result.push(distance(&x[i], &x[j], metric));
        }
    }
    result
}

// ---------------------------------------------------------------------------
// KD-Tree
// ---------------------------------------------------------------------------

/// Internal KD-tree node.
#[derive(Debug)]
enum KDNode {
    /// The points at these positions of `KDTree::indices`.
    Leaf(std::ops::Range<usize>),
    Internal {
        split_dim: usize,
        split_val: f64,
        left: usize,  // index into nodes vec
        right: usize, // index into nodes vec
    },
}

/// KD-tree for efficient nearest-neighbor and radius queries.
///
/// Supports arbitrary dimensionality. Each node splits its points at the median
/// of the axis along which they spread most, down to leaves of 16 points, so that
/// flat and thin clouds are searched as quickly as others.
#[derive(Debug)]
pub struct KDTree {
    nodes: Vec<KDNode>,
    dimension: usize,
    /// The finite points, leaf after leaf, as indices into the input.
    indices: Vec<usize>,
    /// Their coordinates, `dimension` for each.
    coords: Vec<f64>,
}

const LEAF_SIZE: usize = 16;

/// Helper for the k-NN priority queue: (negative distance, index) so that
/// `BinaryHeap` (max-heap) gives us the farthest neighbor on top.
#[derive(Debug, Clone)]
struct HeapItem {
    dist: f64,
    index: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by distance (farthest on top)
        // Only finite distances are inserted. A failed `partial_cmp` (NaN)
        // must not become `Equal`: that would rank a NaN neighbor level with
        // every finite one.
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
    }
}

impl KDTree {
    /// Build a KD-tree from a set of points.
    ///
    /// All points must have the same dimensionality. Returns an error if the
    /// input is empty or dimensions are inconsistent.
    ///
    /// A point with a NaN or infinite coordinate keeps its index but is never
    /// returned by a query: it has no finite distance to anything.
    pub fn new(points: &[Vec<f64>]) -> Result<Self, String> {
        if points.is_empty() {
            return Err("Cannot build KD-tree from empty point set".into());
        }
        let dimension = points[0].len();
        if dimension == 0 {
            return Err("Points must have at least 1 dimension".into());
        }
        for (i, p) in points.iter().enumerate() {
            if p.len() != dimension {
                return Err(format!(
                    "Point {} has dimension {} but expected {}",
                    i,
                    p.len(),
                    dimension
                ));
            }
        }

        // Non-finite points stay out of the tree. A NaN has no place in the
        // median sort: the sort panicked ("does not correctly implement a total
        // order") or left the halves unordered, and queries then missed finite
        // neighbours.
        let mut indices: Vec<usize> = (0..points.len())
            .filter(|&i| is_finite_point(&points[i]))
            .collect();
        let mut nodes = Vec::new();
        let all = 0..indices.len();
        build_node(points, dimension, &mut indices, all, &mut nodes);
        let coords = indices
            .iter()
            .flat_map(|&i| points[i].iter().copied())
            .collect();
        Ok(KDTree {
            nodes,
            dimension,
            indices,
            coords,
        })
    }

    /// Index and coordinates of the points at `range` of the tree's order.
    fn points_at(&self, range: &std::ops::Range<usize>) -> impl Iterator<Item = (usize, &[f64])> {
        let coords = &self.coords[range.start * self.dimension..range.end * self.dimension];
        let indices = self.indices[range.clone()].iter().copied();
        indices.zip(coords.chunks_exact(self.dimension))
    }

    /// Find the `k` nearest neighbors of `point`.
    ///
    /// Returns `(index, distance)` pairs sorted by ascending distance, and by
    /// index where distances are equal.
    pub fn query(&self, point: &[f64], k: usize) -> Vec<(usize, f64)> {
        assert_eq!(
            point.len(),
            self.dimension,
            "Query point dimension mismatch"
        );
        if k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }

        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
        self.knn_search(0, point, k, &mut heap);

        let mut result: Vec<(usize, f64)> = heap.into_iter().map(|h| (h.index, h.dist)).collect();
        result.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        result
    }

    fn knn_search(
        &self,
        node_idx: usize,
        point: &[f64],
        k: usize,
        heap: &mut BinaryHeap<HeapItem>,
    ) {
        #[cfg(test)]
        tests::VISITED.with(|count| count.set(count.get() + 1));
        match &self.nodes[node_idx] {
            KDNode::Leaf(range) => {
                for (index, pt) in self.points_at(range) {
                    let d = euclidean_dist(point, pt);
                    // Non-finite distances are not neighbors. Inserting one
                    // makes `HeapItem::cmp` report `Equal` against every
                    // finite distance, so the heap treats NaN as both the
                    // worst and the best and the far-child test below
                    // (`diff.abs() < worst`) never fires.
                    if !d.is_finite() {
                        continue;
                    }
                    if heap.len() < k {
                        heap.push(HeapItem { dist: d, index });
                    } else if let Some(top) = heap.peek()
                        && d < top.dist
                    {
                        heap.pop();
                        heap.push(HeapItem { dist: d, index });
                    }
                }
            }
            KDNode::Internal {
                split_dim,
                split_val,
                left,
                right,
            } => {
                let diff = point[*split_dim] - split_val;
                let (near, far) = if diff <= 0.0 {
                    (*left, *right)
                } else {
                    (*right, *left)
                };

                self.knn_search(near, point, k, heap);

                // Check if we need to search the far side
                let should_search_far =
                    heap.len() < k || diff.abs() < heap.peek().map_or(f64::INFINITY, |h| h.dist);

                if should_search_far {
                    self.knn_search(far, point, k, heap);
                }
            }
        }
    }

    /// Find all point indices within Euclidean `radius` of `point`.
    pub fn query_ball(&self, point: &[f64], radius: f64) -> Vec<usize> {
        assert_eq!(
            point.len(),
            self.dimension,
            "Query point dimension mismatch"
        );
        let mut result = Vec::new();
        if !self.nodes.is_empty() {
            self.ball_search(0, point, radius, &mut result);
        }
        result
    }

    fn ball_search(&self, node_idx: usize, point: &[f64], radius: f64, result: &mut Vec<usize>) {
        match &self.nodes[node_idx] {
            KDNode::Leaf(range) => {
                for (index, pt) in self.points_at(range) {
                    if euclidean_dist(point, pt) <= radius {
                        result.push(index);
                    }
                }
            }
            KDNode::Internal {
                split_dim,
                split_val,
                left,
                right,
            } => {
                let diff = point[*split_dim] - split_val;
                let (near, far) = if diff <= 0.0 {
                    (*left, *right)
                } else {
                    (*right, *left)
                };

                self.ball_search(near, point, radius, result);

                if diff.abs() <= radius {
                    self.ball_search(far, point, radius, result);
                }
            }
        }
    }

    /// Find all pairs of points `(i, j)` with `i < j` within Euclidean
    /// distance `radius` of each other.
    ///
    /// Uses the KD-tree for efficient pruning; for each point queries the
    /// tree for neighbors within `radius`.
    pub fn query_pairs(&self, radius: f64) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for (i, point) in self.points_at(&(0..self.indices.len())) {
            let neighbors = self.query_ball(point, radius);
            for j in neighbors {
                if j > i {
                    pairs.push((i, j));
                }
            }
        }
        pairs.sort();
        pairs.dedup();
        pairs
    }
}

/// Build the subtree of the points at `range` of `order`, bringing them into the
/// order of the leaves, and return its node index.
///
/// Taking the axes in turn wasted a level on every axis along which the points do
/// not spread: on a line two levels of three put equal coordinates on both
/// sides, and a query had to search both.
fn build_node(
    points: &[Vec<f64>],
    dimension: usize,
    order: &mut [usize],
    range: std::ops::Range<usize>,
    nodes: &mut Vec<KDNode>,
) -> usize {
    let node_idx = nodes.len();
    let part = &mut order[range.clone()];
    if part.len() <= LEAF_SIZE {
        part.sort_unstable();
        nodes.push(KDNode::Leaf(range));
        return node_idx;
    }

    let mut low = points[part[0]].clone();
    let mut high = low.clone();
    for &i in part.iter() {
        for ((low, high), &v) in low.iter_mut().zip(&mut high).zip(&points[i]) {
            *low = low.min(v);
            *high = high.max(v);
        }
    }
    let extent = |&axis: &usize| high[axis] - low[axis];
    let split_dim = (0..dimension)
        .rev() // The first axis wins a tie.
        .max_by(|a, b| extent(a).total_cmp(&extent(b)))
        .unwrap_or(0);

    let half = part.len() / 2;
    let (_, &mut median, _) = part.select_nth_unstable_by(half, |&a, &b| {
        points[a][split_dim]
            .total_cmp(&points[b][split_dim])
            .then(a.cmp(&b))
    });
    // Reserve the slot: the children come after it.
    nodes.push(KDNode::Leaf(0..0));
    let mid = range.start + half;
    let left = build_node(points, dimension, order, range.start..mid, nodes);
    let right = build_node(points, dimension, order, mid..range.end, nodes);
    nodes[node_idx] = KDNode::Internal {
        split_dim,
        split_val: points[median][split_dim],
        left,
        right,
    };
    node_idx
}

/// True when every coordinate is finite.
fn is_finite_point(p: &[f64]) -> bool {
    p.iter().all(|v| v.is_finite())
}

/// Euclidean distance between two slices.
fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Nodes looked at by the k-NN searches of this thread.
        pub(super) static VISITED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Mean number of nodes a search for 20 neighbours visits, over 100 of the
    /// points, and a check of the distances against a scan of all points.
    fn nodes_per_query(points: &[Vec<f64>]) -> f64 {
        let tree = KDTree::new(points).unwrap();
        let queries: Vec<_> = points.iter().step_by(points.len() / 100).collect();
        VISITED.with(|count| count.set(0));
        let found: Vec<_> = queries.iter().map(|q| tree.query(q, 20)).collect();
        let visited = VISITED.with(|count| count.get()) as f64 / queries.len() as f64;
        for (query, found) in queries.iter().zip(found) {
            let mut all: Vec<f64> = points.iter().map(|p| euclidean_dist(query, p)).collect();
            all.sort_by(f64::total_cmp);
            let found: Vec<f64> = found.iter().map(|f| f.1).collect();
            assert_eq!(found, all[..20]);
        }
        visited
    }

    /// Taking the axes in turn visited 400 nodes on the line and 90 on the floor.
    #[test]
    fn flat_and_thin_clouds_are_searched_as_quickly_as_others() {
        // Weyl sequences: evenly spread, without a lattice along the axes.
        let steps = [
            0.819_172_513_396_164_4,
            0.671_043_606_703_789,
            0.549_700_477_901_97,
        ];
        let cloud = |size: [f64; 3]| -> Vec<Vec<f64>> {
            (1..=20_000)
                .map(|i| {
                    (0..3)
                        .map(|k| (i as f64 * steps[k]).fract() * size[k])
                        .collect()
                })
                .collect()
        };
        for size in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let line = nodes_per_query(&cloud(size));
            assert!(line < 40.0, "{line} nodes on a line of extent {size:?}");
        }
        let floor = nodes_per_query(&cloud([1.0, 1.0, 0.0]));
        assert!(floor < 60.0, "{floor} nodes on a floor");
    }

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn test_kdtree_knn_basic() {
        let points = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 1.0],
            vec![0.5, 0.5],
        ];
        let tree = KDTree::new(&points).unwrap();
        let neighbors = tree.query(&[0.0, 0.0], 1);
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0].0, 0);
        assert!(approx_eq(neighbors[0].1, 0.0, 1e-12));
    }

    #[test]
    fn test_kdtree_knn_multiple() {
        let points = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![10.0, 10.0],
        ];
        let tree = KDTree::new(&points).unwrap();
        let neighbors = tree.query(&[0.1, 0.1], 3);
        assert_eq!(neighbors.len(), 3);
        // Closest should be (0,0), then (1,0) or (0,1)
        assert_eq!(neighbors[0].0, 0);
        // The 3 nearest should NOT include (10,10)
        let indices: Vec<usize> = neighbors.iter().map(|n| n.0).collect();
        assert!(!indices.contains(&3));
    }

    #[test]
    fn test_kdtree_query_ball() {
        let points = vec![
            vec![0.0, 0.0],
            vec![0.5, 0.0],
            vec![2.0, 0.0],
            vec![5.0, 5.0],
        ];
        let tree = KDTree::new(&points).unwrap();
        let mut result = tree.query_ball(&[0.0, 0.0], 1.0);
        result.sort();
        // Should include point 0 (dist=0) and point 1 (dist=0.5)
        assert!(result.contains(&0));
        assert!(result.contains(&1));
        assert!(!result.contains(&2)); // dist=2
        assert!(!result.contains(&3)); // dist=~7
    }

    #[test]
    fn test_kdtree_query_pairs() {
        let points = vec![vec![0.0], vec![0.5], vec![1.0], vec![10.0]];
        let tree = KDTree::new(&points).unwrap();
        let pairs = tree.query_pairs(0.6);
        // Within distance 0.6: (0,1) dist=0.5, (1,2) dist=0.5
        assert!(pairs.contains(&(0, 1)));
        assert!(pairs.contains(&(1, 2)));
        assert!(!pairs.contains(&(0, 2))); // dist=1.0
        assert!(!pairs.contains(&(2, 3))); // dist=9.0
    }

    #[test]
    fn test_cdist_known() {
        let xa = vec![vec![0.0, 0.0], vec![1.0, 0.0]];
        let xb = vec![vec![0.0, 1.0], vec![1.0, 1.0]];
        let d = cdist(&xa, &xb, DistanceMetric::Euclidean);
        assert_eq!(d.shape(), (2, 2));
        assert!(approx_eq(d[(0, 0)], 1.0, 1e-12)); // (0,0)->(0,1) = 1
        assert!(approx_eq(d[(0, 1)], 2.0_f64.sqrt(), 1e-12)); // (0,0)->(1,1) = sqrt(2)
        assert!(approx_eq(d[(1, 0)], 2.0_f64.sqrt(), 1e-12)); // (1,0)->(0,1) = sqrt(2)
        assert!(approx_eq(d[(1, 1)], 1.0, 1e-12)); // (1,0)->(1,1) = 1
    }

    #[test]
    fn test_pdist() {
        let x = vec![vec![0.0], vec![1.0], vec![3.0]];
        let d = pdist(&x, DistanceMetric::Euclidean);
        // (0,1)=1, (0,2)=3, (1,2)=2
        assert_eq!(d.len(), 3);
        assert!(approx_eq(d[0], 1.0, 1e-12));
        assert!(approx_eq(d[1], 3.0, 1e-12));
        assert!(approx_eq(d[2], 2.0, 1e-12));
    }

    #[test]
    fn test_distance_metrics() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];

        assert!(approx_eq(
            distance(&a, &b, DistanceMetric::Euclidean),
            5.0,
            1e-12
        ));
        assert!(approx_eq(
            distance(&a, &b, DistanceMetric::Manhattan),
            7.0,
            1e-12
        ));
        assert!(approx_eq(
            distance(&a, &b, DistanceMetric::Chebyshev),
            4.0,
            1e-12
        ));
        assert!(approx_eq(
            distance(&a, &b, DistanceMetric::Minkowski(2.0)),
            5.0,
            1e-12
        ));
    }

    /// The p -> infinity limit of Minkowski is the Chebyshev distance: the
    /// largest absolute coordinate difference. Evaluating the formula as
    /// written gives `inf^0`, i.e. `1`, for any pair with a nonzero
    /// difference, so a difference of 4 came back as 1.
    #[test]
    fn test_minkowski_infinite_p_is_chebyshev() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert!(approx_eq(
            distance(&a, &b, DistanceMetric::Minkowski(f64::INFINITY)),
            4.0,
            1e-12
        ));

        // A lone coordinate differing by 4 must not come back as 1.
        let c = vec![4.0];
        let d = vec![0.0];
        assert!(approx_eq(
            distance(&c, &d, DistanceMetric::Minkowski(f64::INFINITY)),
            4.0,
            1e-12
        ));

        // Identical points stay at 0.
        assert!(approx_eq(
            distance(&c, &c, DistanceMetric::Minkowski(f64::INFINITY)),
            0.0,
            1e-12
        ));
    }

    #[test]
    fn test_kdtree_3d() {
        let points = vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0],
            vec![2.0, 2.0, 2.0],
            vec![0.1, 0.1, 0.1],
        ];
        let tree = KDTree::new(&points).unwrap();
        let nn = tree.query(&[0.0, 0.0, 0.0], 2);
        assert_eq!(nn.len(), 2);
        assert_eq!(nn[0].0, 0); // exact match
        assert_eq!(nn[1].0, 3); // (0.1, 0.1, 0.1) is next closest
    }

    #[test]
    fn test_kdtree_empty_error() {
        let result = KDTree::new(&[]);
        assert!(result.is_err());
    }

    #[test]
    fn test_kdtree_large() {
        // Build tree with 1000 points and verify k-NN correctness via brute force
        let n = 1000;
        let _dim = 3;
        let points: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let f = i as f64;
                vec![f.sin(), f.cos(), f * 0.01]
            })
            .collect();
        let tree = KDTree::new(&points).unwrap();

        let query = vec![0.5, 0.5, 0.05];
        let k = 5;
        let kd_result = tree.query(&query, k);

        // Brute force
        let mut dists: Vec<(usize, f64)> = points
            .iter()
            .enumerate()
            .map(|(i, p)| (i, euclidean_dist(&query, p)))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        for i in 0..k {
            assert_eq!(kd_result[i].0, dists[i].0, "Mismatch at neighbor {}", i);
            assert!(approx_eq(kd_result[i].1, dists[i].1, 1e-10));
        }
    }
}
