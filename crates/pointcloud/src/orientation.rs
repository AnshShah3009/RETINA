//! Giving estimated normals a consistent sign.
//!
//! An estimated normal is an axis: PCA cannot tell the two sides of a surface
//! apart. [`orient_normals`] makes neighbouring normals agree, and
//! [`orient_normals_to_viewpoint`] turns each one towards a sensor. Both follow
//! OpenCV 5.1's `modules/ptcloud/src/normal_estimation.cpp` (Apache-2.0).

use std::cmp::Ordering;

use cv_core::{Error, PointCloud, Result};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

use crate::filters::{FiniteKnn, is_finite_point};

/// An edge of the neighbour graph, between two indices of oriented points.
#[derive(Clone, Copy)]
struct Edge {
    /// `1 - |n_a . n_b|`: 0 for parallel normals, 1 for perpendicular ones.
    weight: f64,
    distance: f64,
    a: u32,
    b: u32,
}

impl Edge {
    /// Most parallel first, then shortest; the indices make the order total, so
    /// the result does not depend on the sort or on the thread count.
    fn order(&self, other: &Self) -> Ordering {
        self.weight
            .total_cmp(&other.weight)
            .then(self.distance.total_cmp(&other.distance))
            .then(self.a.cmp(&other.a))
            .then(self.b.cmp(&other.b))
    }
}

/// Union-find with path halving; the smaller root wins.
struct Components(Vec<u32>);

impl Components {
    fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }

    fn root(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let up = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = up;
            i = up;
        }
        i
    }

    /// Joins two components; false if they already were one.
    fn join(&mut self, a: u32, b: u32) -> bool {
        let (a, b) = (self.root(a), self.root(b));
        if a == b {
            return false;
        }
        self.0[a.max(b) as usize] = a.min(b);
        true
    }
}

/// Orient normals consistently along a minimum spanning tree.
///
/// The method of Hoppe et al. (1992), as Open3D's
/// `orient_normals_consistent_tangent_plane(k)` and OpenCV 5.1's
/// `orientNormalsConsistent`: every point is joined to its `k` nearest
/// neighbours, an edge weighs `1 - |n_a . n_b|`, and the sign spreads along the
/// minimum spanning tree of that graph. Orientation therefore crosses a sharp
/// edge only where no smoother way round exists. The point with the largest `z`
/// starts, with its normal turned to `+z`, so a closed surface ends up with
/// normals pointing outward.
///
/// Parts that no neighbour edge joins are oriented one by one in the same way,
/// each from its own highest point. (OpenCV turns every normal away from the
/// centroid in that case; Open3D adds the edges of a Euclidean spanning tree.)
/// If one surface falls into several parts, use a larger `k`.
///
/// Only signs change. A point with a non-finite coordinate, or with a zero or
/// non-finite normal, passes nothing on and keeps the normal it came with. A
/// cloud without normals, or with a different number of normals than points, is
/// left as it is.
///
/// # Example
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::orient_normals;
/// use nalgebra::{Point3, Vector3};
///
/// let points = (0..5).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect();
/// let up = Vector3::z();
/// let mut cloud = PointCloud::new(points)
///     .with_normals(vec![up, -up, -up, up, -up])?;
/// orient_normals(&mut cloud, 2);
/// assert_eq!(cloud.normals, Some(vec![up; 5]));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn orient_normals(pc: &mut PointCloud, k: usize) {
    let Some(normals) = pc.normals.as_mut() else {
        return;
    };
    if normals.len() != pc.points.len() {
        return;
    }

    let points: Vec<Point3<f64>> = pc.points.iter().map(|p| p.cast()).collect();
    let axes: Vec<Vector3<f64>> = normals
        .iter()
        .map(|n| {
            let n = n.cast::<f64>();
            n / n.norm()
        })
        .collect();
    let usable: Vec<usize> = (0..points.len())
        .filter(|&i| is_finite_point(&points[i]) && axes[i].iter().all(|v| v.is_finite()))
        .collect();
    let Some(tree) = FiniteKnn::new(&points, &usable) else {
        return;
    };

    // The highest point of each part decides its sign: visit parts from there.
    let mut seeds = usable.clone();
    seeds.par_sort_by(|&a, &b| points[b].z.total_cmp(&points[a].z));

    let links = spanning_forest(neighbour_edges(&tree, &points, &axes, &usable, k), &points);

    // `flip[i]`: whether to negate point i's normal; `None` until reached.
    let mut flip: Vec<Option<bool>> = vec![None; points.len()];
    let mut stack = Vec::new();
    for seed in seeds {
        if flip[seed].is_some() {
            continue;
        }
        flip[seed] = Some(axes[seed].z < 0.0);
        stack.push((seed, axes[seed].z < 0.0));
        while let Some((a, a_flipped)) = stack.pop() {
            for &b in links.of(a) {
                let b = b as usize;
                if flip[b].is_none() {
                    let b_flipped = a_flipped != (axes[a].dot(&axes[b]) < 0.0);
                    flip[b] = Some(b_flipped);
                    stack.push((b, b_flipped));
                }
            }
        }
    }

    for (n, f) in normals.iter_mut().zip(flip) {
        if f == Some(true) {
            *n = -*n;
        }
    }
}

/// Every pair of points of which one is among the other's `k` nearest, once.
fn neighbour_edges(
    tree: &FiniteKnn,
    points: &[Point3<f64>],
    axes: &[Vector3<f64>],
    usable: &[usize],
    k: usize,
) -> Vec<Edge> {
    let count = k.saturating_add(1).min(usable.len());
    let mut edges: Vec<Edge> = usable
        .par_iter()
        .flat_map_iter(|&i| {
            // The query returns the point itself as well, except when enough
            // duplicates of it crowd it out.
            let near = tree.query(&points[i], count);
            near.into_iter()
                .filter(move |&(j, _)| j != i)
                .map(move |(j, distance)| Edge {
                    weight: 1.0 - axes[i].dot(&axes[j]).abs(),
                    distance,
                    a: i.min(j) as u32,
                    b: i.max(j) as u32,
                })
        })
        .collect();
    edges.par_sort_unstable_by(Edge::order);
    edges
}

/// The tree edges at each point, in one flat list.
struct Links {
    start: Vec<u32>,
    other: Vec<u32>,
}

impl Links {
    fn of(&self, i: usize) -> &[u32] {
        &self.other[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Kruskal's algorithm on edges in ascending order.
fn spanning_forest(mut edges: Vec<Edge>, points: &[Point3<f64>]) -> Links {
    let n = points.len();
    let mut parts = Components::new(n);
    edges.retain(|e| parts.join(e.a, e.b));

    let mut start = vec![0u32; n + 1];
    for e in &edges {
        start[e.a as usize + 1] += 1;
        start[e.b as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut next = start.clone();
    let mut other = vec![0u32; 2 * edges.len()];
    for e in &edges {
        for (from, to) in [(e.a, e.b), (e.b, e.a)] {
            let slot = &mut next[from as usize];
            other[*slot as usize] = to;
            *slot += 1;
        }
    }
    Links { start, other }
}

/// Turn every normal towards `viewpoint`, usually the position of the sensor
/// that took the cloud.
///
/// As OpenCV 5.1's `orientNormals(cloud, normals, viewpoint)`: a normal is
/// negated when it points away from the viewpoint, each point on its own. This
/// is the right choice for one scan, where every visible surface faces the
/// sensor; use [`orient_normals`] for a merged cloud.
///
/// A point without a finite position, or whose normal is perpendicular to the
/// line of sight, keeps its normal.
///
/// # Errors
///
/// [`Error::InvalidInput`] if the cloud has no normals, has a different number
/// of normals than points, or if `viewpoint` is not finite. The cloud is then
/// unchanged.
///
/// # Example
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::orient_normals_to_viewpoint;
/// use nalgebra::{Point3, Vector3};
///
/// let mut cloud = PointCloud::new(vec![Point3::new(0.0, 0.0, 2.0)])
///     .with_normals(vec![Vector3::z()])?;
/// orient_normals_to_viewpoint(&mut cloud, &Point3::origin())?;
/// assert_eq!(cloud.normals, Some(vec![-Vector3::z()]));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn orient_normals_to_viewpoint(pc: &mut PointCloud, viewpoint: &Point3<f32>) -> Result<()> {
    if !viewpoint.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "viewpoint {viewpoint} is not finite"
        )));
    }
    let points = &pc.points;
    let normals = pc
        .normals
        .as_mut()
        .ok_or_else(|| Error::InvalidInput("the cloud has no normals to orient".into()))?;
    if normals.len() != points.len() {
        return Err(Error::InvalidInput(format!(
            "{} normals for {} points",
            normals.len(),
            points.len()
        )));
    }
    for (n, p) in normals.iter_mut().zip(points) {
        // False for a NaN product, which leaves the normal alone.
        if n.dot(&(viewpoint - p)) < 0.0 {
            *n = -*n;
        }
    }
    Ok(())
}
