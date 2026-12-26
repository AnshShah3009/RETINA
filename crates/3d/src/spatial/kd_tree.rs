use nalgebra::Point3;
use std::collections::BinaryHeap;

/// KDTree for nearest neighbor queries.
///
/// For best performance, use [`KDTree::build`] for bulk construction (O(n log n),
/// produces a balanced tree) rather than repeated [`KDTree::insert`] calls.
///
/// # Relation to `cv_math::spatial::KDTree`
///
/// A generic arbitrary-dimension `f64` KD-tree exists in
/// [`cv_math::spatial::KDTree`] (also re-exported as
/// `cv_math::spatial::KDTree`, and already used by
/// `crate::gpu::point_cloud::compute_normals_cpu_kdtree`). This type is
/// **deliberately not** a thin wrapper around it, because delegation would both
/// change behaviour and regress the hot path:
///
/// * it carries a per-point payload `T` inline (the math tree returns bare
///   indices) and supports incremental [`KDTree::insert`], which the math tree
///   does not;
/// * it returns **squared** distances (`f32`), whereas the math tree returns
///   Euclidean `f64` distances — callers such as `cv-registration` rely on the
///   squared convention, so wrapping would silently change results;
/// * distances stay in `f32` and points are stored inline as `Point3<f32>`,
///   avoiding the per-query `f32`↔`f64` conversion and `Vec<Vec<f64>>`
///   indirection the math tree would introduce inside ICP correspondence
///   search.
///
/// # Points that are not finite
///
/// A point with a NaN or infinite coordinate is at no distance from anything,
/// so [`KDTree::build`] and [`KDTree::insert`] leave it out. A query at such a
/// point finds nothing.
///
/// Prefer this tree for hot 3-D `f32` point-cloud work (ICP, normal
/// estimation); prefer the math tree when arbitrary dimensionality, `f64`
/// precision, `query_ball`/`query_pairs`, or distance metrics are needed.
pub struct KDTree<T: Clone> {
    root: Option<Box<KDNode<T>>>,
}

struct KDNode<T: Clone> {
    point: Point3<f32>,
    data: T,
    left: Option<Box<KDNode<T>>>,
    right: Option<Box<KDNode<T>>>,
    axis: usize,
}

/// Max-heap entry for kNN: ordered by distance so the farthest neighbor is at the top.
struct KnnEntry<T: Clone> {
    dist_sq: f32,
    point: Point3<f32>,
    data: T,
}

impl<T: Clone> PartialEq for KnnEntry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq == other.dist_sq
    }
}
impl<T: Clone> Eq for KnnEntry<T> {}
impl<T: Clone> PartialOrd for KnnEntry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: Clone> Ord for KnnEntry<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist_sq
            .partial_cmp(&other.dist_sq)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// By index and not by `match`: neighbouring nodes split different axes, so the
/// processor cannot guess a branch on the axis.
fn axis_coord(p: &Point3<f32>, axis: usize) -> f32 {
    p.coords.as_slice()[axis]
}

fn is_finite(p: &Point3<f32>) -> bool {
    p.iter().all(|c| c.is_finite())
}

/// The axis along which the points are spread the widest.
///
/// Taking the axes in turn also splits a plane along its normal and a line
/// across itself. The halves then lie on top of each other and a query has to
/// search both: ten neighbours in a line of a million points took 60 times as
/// long as in SciPy's tree, and in a plane 6 times.
fn widest_axis<T>(items: &[(Point3<f32>, T)]) -> usize {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (p, _) in items {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let wider = |a: usize, b: usize| if extent[b] > extent[a] { b } else { a };
    wider(wider(0, 1), 2)
}

fn squared_distance(a: &Point3<f32>, b: &Point3<f32>) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
}

impl<T: Clone> KDTree<T> {
    pub fn new() -> Self {
        Self { root: None }
    }

    pub fn with_capacity(_capacity: usize) -> Self {
        Self::new()
    }

    /// Bulk-build a balanced KDTree from a slice of (point, data) pairs.
    /// O(n log n) construction, produces an optimally balanced tree.
    ///
    /// Changes the order of `items`.
    pub fn build(items: &mut [(Point3<f32>, T)]) -> Self {
        let mut finite = 0;
        for i in 0..items.len() {
            if is_finite(&items[i].0) {
                items.swap(finite, i);
                finite += 1;
            }
        }
        Self {
            root: Self::build_recursive(&mut items[..finite]),
        }
    }

    fn build_recursive(items: &mut [(Point3<f32>, T)]) -> Option<Box<KDNode<T>>> {
        if items.is_empty() {
            return None;
        }
        let axis = widest_axis(items);
        // Partition around median using select_nth_unstable_by
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| {
            axis_coord(&a.0, axis).total_cmp(&axis_coord(&b.0, axis))
        });
        let (left_slice, rest) = items.split_at_mut(mid);
        let (median, right_slice) = rest.split_first_mut().unwrap();
        Some(Box::new(KDNode {
            point: median.0,
            data: median.1.clone(),
            left: Self::build_recursive(left_slice),
            right: Self::build_recursive(right_slice),
            axis,
        }))
    }

    /// Insert a single point. For bulk data, prefer [`KDTree::build`].
    pub fn insert(&mut self, point: Point3<f32>, data: T) {
        if is_finite(&point) {
            Self::insert_below(&mut self.root, point, data);
        }
    }

    fn insert_below(mut place: &mut Option<Box<KDNode<T>>>, point: Point3<f32>, data: T) {
        while let Some(node) = place {
            // The axis of a leaf separates nothing yet, so the first point
            // below it can choose the one that sets it apart most.
            if node.left.is_none() && node.right.is_none() {
                node.axis = (point - node.point).iamax();
            }
            place = if axis_coord(&point, node.axis) < axis_coord(&node.point, node.axis) {
                &mut node.left
            } else {
                &mut node.right
            };
        }
        *place = Some(Box::new(KDNode {
            point,
            data,
            left: None,
            right: None,
            axis: 0,
        }));
    }

    pub fn nearest_neighbor(&self, query: &Point3<f32>) -> Option<(Point3<f32>, T, f32)> {
        let root = self.root.as_ref().filter(|_| is_finite(query))?;
        let mut best = (
            root.point,
            root.data.clone(),
            squared_distance(&root.point, query),
        );
        Self::nearest_recursive(root, query, &mut best);
        Some(best)
    }

    /// The nearest point closer than the square root of `max_distance_sq`.
    ///
    /// Much faster than [`nearest_neighbor`](Self::nearest_neighbor) for a query
    /// far from every point, which that one can only answer by looking at most
    /// of the tree.
    pub fn nearest_within(
        &self,
        query: &Point3<f32>,
        max_distance_sq: f32,
    ) -> Option<(Point3<f32>, T, f32)> {
        let root = self.root.as_ref()?;
        let mut best = (root.point, root.data.clone(), max_distance_sq);
        Self::nearest_recursive(root, query, &mut best);
        (best.2 < max_distance_sq).then_some(best)
    }

    fn nearest_recursive(node: &KDNode<T>, query: &Point3<f32>, best: &mut (Point3<f32>, T, f32)) {
        let dist = squared_distance(&node.point, query);
        if dist < best.2 {
            *best = (node.point, node.data.clone(), dist);
        }

        let diff = axis_coord(query, node.axis) - axis_coord(&node.point, node.axis);
        let (first, second) = if diff < 0.0 {
            (&node.left, &node.right)
        } else {
            (&node.right, &node.left)
        };

        if let Some(child) = first {
            Self::nearest_recursive(child, query, best);
        }
        if diff * diff < best.2
            && let Some(child) = second
        {
            Self::nearest_recursive(child, query, best);
        }
    }

    pub fn search_radius(&self, query: &Point3<f32>, radius: f32) -> Vec<(Point3<f32>, T, f32)> {
        let mut results = Vec::new();
        let radius_sq = radius * radius;
        if let Some(ref root) = self.root {
            Self::radius_recursive(root, query, radius_sq, &mut results);
        }
        results
    }

    fn radius_recursive(
        node: &KDNode<T>,
        query: &Point3<f32>,
        radius_sq: f32,
        results: &mut Vec<(Point3<f32>, T, f32)>,
    ) {
        let dist = squared_distance(&node.point, query);
        if dist <= radius_sq {
            results.push((node.point, node.data.clone(), dist));
        }

        let diff = axis_coord(query, node.axis) - axis_coord(&node.point, node.axis);
        let (first, second) = if diff < 0.0 {
            (&node.left, &node.right)
        } else {
            (&node.right, &node.left)
        };

        if let Some(child) = first {
            Self::radius_recursive(child, query, radius_sq, results);
        }
        // `<=`, matching the inclusive accept test: with `<` a point exactly
        // on the sphere in the far subtree (e.g. a duplicate of a boundary
        // point) was pruned while its twin in the near subtree was returned.
        if diff * diff <= radius_sq
            && let Some(child) = second
        {
            Self::radius_recursive(child, query, radius_sq, results);
        }
    }

    /// K nearest neighbors using a max-heap for efficient pruning.
    /// Only explores branches that could contain closer points than the current k-th best.
    pub fn k_nearest_neighbors(&self, query: &Point3<f32>, k: usize) -> Vec<(Point3<f32>, T, f32)> {
        if k == 0 || !is_finite(query) {
            return Vec::new();
        }
        let mut heap: BinaryHeap<KnnEntry<T>> = BinaryHeap::with_capacity(k + 1);
        if let Some(ref root) = self.root {
            Self::knn_recursive(root, query, k, &mut heap);
        }
        let mut results: Vec<_> = heap
            .into_iter()
            .map(|e| (e.point, e.data, e.dist_sq))
            .collect();
        results.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        results
    }

    fn knn_recursive(
        node: &KDNode<T>,
        query: &Point3<f32>,
        k: usize,
        heap: &mut BinaryHeap<KnnEntry<T>>,
    ) {
        #[cfg(test)]
        tests::VISITED.with(|v| v.set(v.get() + 1));
        let dist = squared_distance(&node.point, query);

        if heap.len() < k {
            heap.push(KnnEntry {
                dist_sq: dist,
                point: node.point,
                data: node.data.clone(),
            });
        } else if dist < heap.peek().unwrap().dist_sq {
            heap.pop();
            heap.push(KnnEntry {
                dist_sq: dist,
                point: node.point,
                data: node.data.clone(),
            });
        }

        let diff = axis_coord(query, node.axis) - axis_coord(&node.point, node.axis);
        let (first, second) = if diff < 0.0 {
            (&node.left, &node.right)
        } else {
            (&node.right, &node.left)
        };

        if let Some(child) = first {
            Self::knn_recursive(child, query, k, heap);
        }

        // Prune: only explore the other side if it could contain closer points
        let worst = if heap.len() < k {
            f32::MAX
        } else {
            heap.peek().unwrap().dist_sq
        };
        if diff * diff < worst
            && let Some(child) = second
        {
            Self::knn_recursive(child, query, k, heap);
        }
    }
}

impl<T: Clone> Default for KDTree<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Nodes that `knn_recursive` looked at.
        pub(super) static VISITED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Flat clouds are not harder to search than full ones. With the axes in
    /// turn the plane took 388 and the line 3368 nodes per query.
    #[test]
    fn queries_on_a_plane_or_a_line_visit_few_nodes() {
        use rand::{RngExt, SeedableRng, rngs::StdRng};
        for spread in [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]] {
            let mut rng = StdRng::seed_from_u64(1);
            let mut point = || Point3::from(spread.map(|s: f32| s * rng.random::<f32>()));
            let mut items: Vec<_> = (0..100_000).map(|i| (point(), i)).collect();
            let tree = KDTree::build(&mut items);
            VISITED.set(0);
            for _ in 0..200 {
                tree.k_nearest_neighbors(&point(), 10);
            }
            let visited = VISITED.get() / 200;
            assert!(visited < 80, "{spread:?}: {visited} nodes per query");
        }
    }

    #[test]
    fn test_k_nearest_neighbors_zero_k_returns_empty() {
        let mut items = vec![
            (Point3::new(0.0, 0.0, 0.0), 0usize),
            (Point3::new(1.0, 0.0, 0.0), 1usize),
            (Point3::new(2.0, 0.0, 0.0), 2usize),
        ];
        let tree = KDTree::build(&mut items);
        // k == 0 must not panic (previously hit `heap.peek().unwrap()`).
        assert!(
            tree.k_nearest_neighbors(&Point3::new(0.5, 0.0, 0.0), 0)
                .is_empty()
        );
    }

    #[test]
    fn nearest_within_is_the_nearest_neighbor_or_nothing() {
        let coordinate = |i: usize| (i * 7919 % 1009) as f32 / 1009.0;
        let point = |i: usize| Point3::new(coordinate(i), coordinate(i + 335), coordinate(i + 671));
        let mut items: Vec<_> = (0..300).map(|i| (point(i), i)).collect();
        let tree = KDTree::build(&mut items);
        let (mut near, mut far) = (0, 0);
        for i in 300..500 {
            let query = point(i);
            let (_, index, d2) = tree.nearest_neighbor(&query).unwrap();
            // The distance itself is outside.
            for limit in [0.0, 0.5 * d2, d2, 1.01 * d2, f32::INFINITY] {
                let found = tree.nearest_within(&query, limit).map(|(_, i, d)| (i, d));
                assert_eq!(found, (d2 < limit).then_some((index, d2)));
                *if found.is_some() { &mut near } else { &mut far } += 1;
            }
        }
        assert_eq!((near, far), (400, 600));
        let empty = KDTree::<usize>::build(&mut []);
        assert!(empty.nearest_within(&point(0), 1.0).is_none());
    }
}
