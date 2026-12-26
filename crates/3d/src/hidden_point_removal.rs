//! Hidden Point Removal (HPR) — Katz, Tal & Basri (SIGGRAPH 2007).
//!
//! Determines which points in a point cloud are visible from a given viewpoint
//! without mesh reconstruction, using the spherical flipping operator and
//! convex hull test.
//!
//! # Algorithm
//!
//! 1. Translate the point cloud so the viewpoint is at the origin.
//! 2. **Spherical flip:** For each point p, compute
//!    `p' = p + 2(R - ||p||) * (p / ||p||)`
//!    where R is a radius parameter.
//! 3. Add the origin (viewpoint) to the flipped point set.
//! 4. Compute the 3D convex hull of the flipped points + origin.
//! 5. Original points whose flipped versions lie on the convex hull are visible.
//!
//! # Reference
//!
//! S. Katz, A. Tal, R. Basri, "Direct Visibility of Point Sets",
//! ACM SIGGRAPH 2007.

use nalgebra::Point3;
use rayon::prelude::*;

// ── Public types ─────────────────────────────────────────────────────────────

/// Result of hidden point removal.
#[derive(Debug, Clone)]
pub struct HprResult {
    /// Indices of visible points in the original point cloud.
    pub visible_indices: Vec<usize>,
    /// Boolean mask aligned with the input: `true` = visible.
    pub visibility_mask: Vec<bool>,
}

// ── Public API ───────────────────────────────────────────────────────────────

/// Hidden Point Removal using the Katz-Tal-Basri spherical flipping operator.
///
/// # Arguments
/// * `points`    – Input point cloud as a slice of 3D points.
/// * `viewpoint` – Camera / eye position.
/// * `radius`    – Flipping radius parameter.  Larger values leave more
///   points visible.  Pass `0.0` for 2.5 times the distance from the viewpoint
///   to the farthest point.
///
/// # Returns
/// An [`HprResult`] containing both the visible indices and a boolean mask.
///
/// # Errors
/// Returns `Err` if the point cloud has fewer than 4 finite points
/// (a convex hull in 3D requires at least 4 non-coplanar points). Points with a
/// coordinate that is not finite are never visible.
///
/// It also returns `Err` when the *flipped* point set is degenerate —
/// collinear, coplanar or coincident — which happens when the input cloud has no
/// three-dimensional extent. The algorithm needs an initial tetrahedron, so
/// there is no hull to compute and no visibility answer to give. Reporting the
/// degeneracy matters: this path used to mark every point visible and return
/// `Ok`, so 11 collinear points viewed from `(0, 0, 20)` came back as 11/11
/// visible when in fact the 10 points behind the nearest one are exactly
/// occluded by it.
pub fn hidden_point_removal(
    points: &[Point3<f64>],
    viewpoint: &Point3<f64>,
    radius: f64,
) -> Result<HprResult, String> {
    if points.len() < 4 {
        return Err("Need at least 4 points for HPR".into());
    }

    // 1. Translate so viewpoint is at origin (parallel).
    let translated: Vec<Point3<f64>> = points
        .par_iter()
        .map(|p| Point3::new(p.x - viewpoint.x, p.y - viewpoint.y, p.z - viewpoint.z))
        .collect();

    // Auto-compute radius if not provided.
    let r = if radius <= 0.0 {
        auto_radius(&translated)
    } else {
        radius
    };

    // 2. Spherical flip (parallel).
    let flipped: Vec<Point3<f64>> = translated
        .par_iter()
        .map(|p| {
            let norm = p.coords.norm();
            if norm == 0.0 {
                Point3::origin()
            } else {
                Point3::from(p.coords * (1.0 + 2.0 * (r - norm) / norm))
            }
        })
        .collect();

    // 3. Convex hull of flipped points and the origin (viewpoint).  A degenerate
    //    hull (collinear, coplanar or coincident points) is reported rather than
    //    answered with "everything is visible".
    let is_finite = |p: &Point3<f64>| p.iter().all(|c| c.is_finite());
    let finite: Vec<usize> = (0..flipped.len())
        .filter(|&i| is_finite(&flipped[i]))
        .collect();
    if finite.len() < 4 {
        return Err("Need at least 4 finite points for HPR".into());
    }
    let hull_points: Vec<Point3<f64>> = finite
        .iter()
        .map(|&i| flipped[i])
        .chain([Point3::origin()])
        .collect();
    let on_hull = convex_hull_3d_membership(&hull_points)
        .map_err(|why| format!("Degenerate point set for HPR: {why}"))?;

    // 4. Points whose flipped versions are on the hull are visible.
    let visible_indices: Vec<usize> = finite
        .iter()
        .zip(&on_hull)
        .filter(|&(_, &on)| on)
        .map(|(&i, _)| i)
        .collect();
    let mut visibility_mask = vec![false; points.len()];
    for &i in &visible_indices {
        visibility_mask[i] = true;
    }

    Ok(HprResult {
        visible_indices,
        visibility_mask,
    })
}

/// Convenience: return only the visible points (not indices).
pub fn select_visible_points(
    points: &[Point3<f64>],
    viewpoint: &Point3<f64>,
    radius: f64,
) -> Result<Vec<Point3<f64>>, String> {
    let result = hidden_point_removal(points, viewpoint, radius)?;
    Ok(result.visible_indices.iter().map(|&i| points[i]).collect())
}

// ── Internals ────────────────────────────────────────────────────────────────

/// Auto-compute flipping radius.
///
/// Following the Katz et al. paper, the radius should be large enough that all
/// flipped points end up outside the original cloud, but not so large that the
/// discrimination vanishes.  We use `R = gamma * max_dist` where gamma is
/// tuned to provide good results for typical point clouds.
fn auto_radius(points: &[Point3<f64>]) -> f64 {
    let max_dist = points
        .iter()
        .map(|p| p.coords.norm())
        .filter(|d| d.is_finite())
        .fold(0.0, f64::max);
    if max_dist == 0.0 {
        return 1.0;
    }
    // gamma ~ 2-3 works well in practice (Open3D uses a similar range).
    // We use 2.5 * max_distance as a balanced default.
    2.5 * max_dist
}

// ── 3D convex hull (quickhull) ──────────────────────────────────────────────
//
// We only need to know *which* point indices are corners of the hull, so the
// result is a boolean membership vector.
//
// Every "is this point beyond that facet" is the exact predicate
// `robust::orient3d`. The first version compared an unnormalised plane distance,
// which grows with the cube of the unit of length, with an absolute 1e-10: in a
// cloud of a few centimetres only some of the facets that a point sees passed,
// the hole they left had no closed rim, and wrong facets were added faster than
// they were removed, until memory ran out.

/// How far from a line or plane, relative to the size of the point set, the
/// first tetrahedron must reach. Below it the set counts as flat.
const FLAT: f64 = 1e-10;

/// A triangle of the hull, counter-clockwise seen from outside.
struct Facet {
    v: [usize; 3],
    /// The facet across the edge `v[k] -> v[k + 1]`.
    neighbor: [usize; 3],
    /// Points beyond this facet that are not part of the hull yet.
    outside: Vec<usize>,
    /// The last corner that saw this facet, which then removed it.
    seen_by: Option<usize>,
}

struct Hull<'a> {
    points: &'a [Point3<f64>],
    facets: Vec<Facet>,
}

impl Hull<'_> {
    /// Positive if `p` lies beyond facet `f`, zero if in its plane; the size is
    /// proportional to the distance from the plane.
    fn beyond(&self, f: usize, p: usize) -> f64 {
        let [a, b, c] = self.facets[f].v;
        -orient(self.points, [a, b, c, p])
    }

    fn push(&mut self, v: [usize; 3], neighbor: [usize; 3]) {
        self.facets.push(Facet {
            v,
            neighbor,
            outside: Vec::new(),
            seen_by: None,
        });
    }

    /// Hand each point to the first of the facets `from..` it lies beyond. A
    /// point beyond none of them is inside the hull.
    fn distribute(&mut self, points: impl Iterator<Item = usize>, from: usize) {
        for p in points {
            if let Some(f) = (from..self.facets.len()).find(|&f| self.beyond(f, p) > 0.0) {
                self.facets[f].outside.push(p);
            }
        }
    }

    /// The facets that `p` sees, starting at `first`, and the rim around them:
    /// the edges `(a, b)` in the direction of the facet that is removed, with
    /// the facet that stays.
    ///
    /// Facets in one plane with `p` count as seen. That keeps the rim a single
    /// loop and leaves no triangle whose corners are on one line.
    fn seen_from(&mut self, first: usize, p: usize) -> (Vec<usize>, Vec<(usize, usize, usize)>) {
        let mut seen = vec![first];
        self.facets[first].seen_by = Some(p);
        let mut rim = Vec::new();
        let mut next = 0;
        while next < seen.len() {
            let Facet { v, neighbor, .. } = self.facets[seen[next]];
            for k in 0..3 {
                let other = neighbor[k];
                if self.facets[other].seen_by == Some(p) {
                    continue;
                }
                if self.beyond(other, p) >= 0.0 {
                    self.facets[other].seen_by = Some(p);
                    seen.push(other);
                } else {
                    rim.push((v[k], v[(k + 1) % 3], other));
                }
            }
            next += 1;
        }
        (seen, rim)
    }

    /// Replace the facets that `p` sees by a cone from their rim to `p`.
    /// `facet_at` is scratch space with one entry per point.
    fn add_corner(&mut self, first: usize, p: usize, facet_at: &mut [usize]) {
        let (seen, rim) = self.seen_from(first, p);
        let start = self.facets.len();
        for (i, &(a, _, _)) in rim.iter().enumerate() {
            facet_at[a] = start + i;
        }
        for &(a, b, other) in &rim {
            let new = self.facets.len();
            self.push([a, b, p], [other, facet_at[b], new]);
            let stays = &mut self.facets[other];
            for k in 0..3 {
                if stays.v[k] == b && stays.v[(k + 1) % 3] == a {
                    stays.neighbor[k] = new;
                }
            }
        }
        for new in start..self.facets.len() {
            let after = self.facets[new].neighbor[1];
            self.facets[after].neighbor[2] = new;
        }
        for f in seen {
            let orphans = std::mem::take(&mut self.facets[f].outside);
            self.distribute(orphans.into_iter().filter(|&q| q != p), start);
        }
    }
}

/// Shewchuk's exact test: positive if `d` is on the side of the triangle
/// `a, b, c` from which it looks clockwise.
fn orient(points: &[Point3<f64>], [a, b, c, d]: [usize; 4]) -> f64 {
    let coord = |i: usize| robust::Coord3D {
        x: points[i].x,
        y: points[i].y,
        z: points[i].z,
    };
    robust::orient3d(coord(a), coord(b), coord(c), coord(d))
}

/// Four points that span a volume, or what is wrong with the point set.
fn find_initial_tetrahedron(points: &[Point3<f64>]) -> Result<[usize; 4], String> {
    let farthest = |distance: &dyn Fn(&Point3<f64>) -> f64| -> (usize, f64) {
        let mut best = (0, 0.0);
        for (i, p) in points.iter().enumerate() {
            let d = distance(p);
            if d > best.1 {
                best = (i, d);
            }
        }
        best
    };
    let origin = points[0];
    let (i1, size) = farthest(&|p| (p - origin).norm());
    if size == 0.0 {
        return Err("All points are coincident".into());
    }
    let along = (points[i1] - origin) / size;
    let (i2, width) = farthest(&|p| (p - origin).cross(&along).norm());
    if width <= FLAT * size {
        return Err("All points are collinear".into());
    }
    let normal = along.cross(&(points[i2] - origin)) / width;
    let (i3, height) = farthest(&|p| (p - origin).dot(&normal).abs());
    if height <= FLAT * size || orient(points, [0, i1, i2, i3]) == 0.0 {
        return Err("All points are coplanar".into());
    }
    Ok([0, i1, i2, i3])
}

/// The corners of the convex hull of finite points, as a mask, or why there is
/// none. Of several equal points one is marked, and none inside a facet or an
/// edge.
fn convex_hull_3d_membership(points: &[Point3<f64>]) -> Result<Vec<bool>, String> {
    let mut on_hull = vec![false; points.len()];
    for v in convex_hull_facets(points)?.into_iter().flatten() {
        on_hull[v] = true;
    }
    Ok(on_hull)
}

/// The triangles of the convex hull of finite points, counter-clockwise seen
/// from outside.
///
/// # Errors
/// Returns `Err` with the degeneracy's description when no initial tetrahedron
/// can be formed — the points are coincident, collinear or coplanar.
///
/// The previous code treated that case as "everything is on the hull" and
/// returned a full mask anyway. That is not a conservative fallback, it is a
/// confident wrong answer: with 11 collinear points on the z-axis viewed from
/// `(0, 0, 20)`, the nearest point is the only visible one and the other 10 are
/// exactly occluded by it, yet the function reported 11/11 visible. A 3D hull
/// genuinely cannot answer here — it has no facets to start from — so the
/// degeneracy is reported instead.
fn convex_hull_facets(points: &[Point3<f64>]) -> Result<Vec<[usize; 3]>, String> {
    if points.len() < 4 {
        return Err("Need at least 4 points for convex hull".into());
    }
    let [a, mut b, mut c, d] = find_initial_tetrahedron(points)?;
    // Wind `a, b, c` so that `d` is behind it.
    if orient(points, [a, b, c, d]) < 0.0 {
        std::mem::swap(&mut b, &mut c);
    }
    let mut hull = Hull {
        points,
        facets: Vec::new(),
    };
    hull.push([a, b, c], [1, 2, 3]);
    hull.push([b, a, d], [0, 3, 2]);
    hull.push([c, b, d], [0, 1, 3]);
    hull.push([a, c, d], [0, 2, 1]);
    let corners = [a, b, c, d];
    hull.distribute((0..points.len()).filter(|p| !corners.contains(p)), 0);

    // Each round adds one corner, which never comes up again, so this ends
    // after at most one round per point.
    let mut facet_at = vec![0; points.len()];
    let mut f = 0;
    while f < hull.facets.len() {
        let mut farthest = (0.0, usize::MAX);
        for &p in &hull.facets[f].outside {
            let distance = hull.beyond(f, p);
            if distance > farthest.0 {
                farthest = (distance, p);
            }
        }
        if farthest.1 != usize::MAX {
            hull.add_corner(f, farthest.1, &mut facet_at);
        }
        f += 1;
    }

    Ok(hull
        .facets
        .iter()
        .filter(|facet| facet.seen_by.is_none())
        .map(|facet| facet.v)
        .collect())
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Generate points on a unit sphere using a Fibonacci lattice.
    fn sphere_points(n: usize) -> Vec<Point3<f64>> {
        let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
        (0..n)
            .map(|i| {
                let theta = 2.0 * PI * (i as f64) / golden;
                let phi = (1.0 - 2.0 * (i as f64 + 0.5) / n as f64).acos();
                Point3::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos())
            })
            .collect()
    }

    #[test]
    fn test_hpr_sphere_from_outside() {
        let points = sphere_points(200);
        let viewpoint = Point3::new(0.0, 0.0, 5.0);
        let result = hidden_point_removal(&points, &viewpoint, 0.0).unwrap();

        let mut front_visible = 0;
        let mut back_visible = 0;
        for &i in &result.visible_indices {
            if points[i].z > 0.2 {
                front_visible += 1;
            }
            if points[i].z < -0.2 {
                back_visible += 1;
            }
        }

        let front_total = points.iter().filter(|p| p.z > 0.2).count();
        assert!(
            front_visible as f64 / front_total as f64 > 0.7,
            "Expected most front-facing points to be visible, got {}/{}",
            front_visible,
            front_total
        );

        let back_total = points.iter().filter(|p| p.z < -0.2).count();
        assert!(
            (back_visible as f64) < (back_total as f64 * 0.3),
            "Expected few back-facing points to be visible, got {}/{}",
            back_visible,
            back_total
        );
    }

    #[test]
    fn test_hpr_select_visible() {
        let points = sphere_points(50);
        let viewpoint = Point3::new(0.0, 0.0, 5.0);
        let visible = select_visible_points(&points, &viewpoint, 0.0).unwrap();
        assert!(!visible.is_empty());
        assert!(visible.len() <= points.len());
    }

    #[test]
    fn test_hpr_too_few_points() {
        let points = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ];
        let viewpoint = Point3::new(0.0, 0.0, 5.0);
        assert!(hidden_point_removal(&points, &viewpoint, 0.0).is_err());
    }

    #[test]
    fn test_hpr_cube_dense_faces() {
        let mut points = Vec::new();
        let mut face_labels = Vec::new();

        let steps = 5;
        for i in 0..steps {
            for j in 0..steps {
                let u = -0.5 + (i as f64 + 0.5) / steps as f64;
                let v = -0.5 + (j as f64 + 0.5) / steps as f64;

                points.push(Point3::new(0.5, u, v));
                face_labels.push("+X");
                points.push(Point3::new(-0.5, u, v));
                face_labels.push("-X");
                points.push(Point3::new(u, 0.5, v));
                face_labels.push("+Y");
                points.push(Point3::new(u, -0.5, v));
                face_labels.push("-Y");
                points.push(Point3::new(u, v, 0.5));
                face_labels.push("+Z");
                points.push(Point3::new(u, v, -0.5));
                face_labels.push("-Z");
            }
        }

        let viewpoint = Point3::new(5.0, 5.0, 5.0);
        let result = hidden_point_removal(&points, &viewpoint, 0.0).unwrap();

        let visible_set: std::collections::HashSet<usize> =
            result.visible_indices.iter().copied().collect();

        let total_per_face = steps * steps;
        let mut visible_counts = std::collections::HashMap::new();
        for (i, label) in face_labels.iter().enumerate() {
            if visible_set.contains(&i) {
                *visible_counts.entry(*label).or_insert(0usize) += 1;
            }
        }

        for face in &["+X", "+Y", "+Z"] {
            let count = visible_counts.get(face).copied().unwrap_or(0);
            assert!(
                count as f64 / total_per_face as f64 > 0.5,
                "Face {} should be mostly visible, got {}/{}",
                face,
                count,
                total_per_face
            );
        }

        for face in &["-X", "-Y", "-Z"] {
            let count = visible_counts.get(face).copied().unwrap_or(0);
            assert!(
                (count as f64) < (total_per_face as f64 * 0.5),
                "Face {} should be mostly hidden, got {}/{}",
                face,
                count,
                total_per_face
            );
        }
    }

    #[test]
    fn test_convex_hull_tetrahedron() {
        let points = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
            Point3::new(0.1, 0.1, 0.1),
        ];
        let on_hull = convex_hull_3d_membership(&points).unwrap();
        assert!(on_hull[0]);
        assert!(on_hull[1]);
        assert!(on_hull[2]);
        assert!(on_hull[3]);
        assert!(!on_hull[4]);
    }

    #[test]
    fn test_convex_hull_cube() {
        let mut points = Vec::new();
        for &x in &[0.0, 1.0] {
            for &y in &[0.0, 1.0] {
                for &z in &[0.0, 1.0] {
                    points.push(Point3::new(x, y, z));
                }
            }
        }
        points.push(Point3::new(0.5, 0.5, 0.5));

        let on_hull = convex_hull_3d_membership(&points).unwrap();
        for i in 0..8 {
            assert!(on_hull[i]);
        }
        assert!(!on_hull[8]);
    }

    /// On small integers many points share planes, lines and positions, and
    /// every test is exact.
    #[test]
    fn hull_of_points_with_many_ties() {
        use rand::{RngExt, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(3);
        let beyond = |points: &[Point3<f64>], [a, b, c]: [usize; 3], p: usize| {
            orient(points, [a, b, c, p]) < 0.0
        };
        for round in 0..300 {
            let side = 2 + round % 5;
            let points: Vec<Point3<f64>> = (0..30)
                .map(|_| Point3::from([0; 3].map(|_| f64::from(rng.random_range(0..side)))))
                .collect();
            let facets = convex_hull_facets(&points).unwrap();
            // Closed: each edge is used once in each direction.
            let mut edges: Vec<_> = facets
                .iter()
                .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
                .collect();
            let mut reversed: Vec<_> = edges.iter().map(|&(a, b)| (b, a)).collect();
            edges.sort_unstable();
            reversed.sort_unstable();
            assert_eq!(edges, reversed, "round {round}");
            edges.dedup();
            assert_eq!(edges.len(), 3 * facets.len(), "round {round}");
            // Nothing is outside ...
            for p in 0..points.len() {
                assert!(facets.iter().all(|&f| !beyond(&points, f, p)));
            }
            // ... and without one of its corners the hull is smaller.
            let on_hull = convex_hull_3d_membership(&points).unwrap();
            for p in (0..points.len()).filter(|&p| on_hull[p]) {
                let mut others = points.clone();
                others.retain(|q| *q != points[p]);
                let Ok(rest) = convex_hull_facets(&others) else {
                    continue;
                };
                others.push(points[p]);
                let last = others.len() - 1;
                assert!(rest.iter().any(|&f| beyond(&others, f, last)));
            }
        }
    }

    #[test]
    fn test_visibility_mask_consistent() {
        let points = sphere_points(100);
        let viewpoint = Point3::new(0.0, 0.0, 5.0);
        let result = hidden_point_removal(&points, &viewpoint, 0.0).unwrap();

        assert_eq!(result.visibility_mask.len(), points.len());
        let mask_count = result.visibility_mask.iter().filter(|&&v| v).count();
        assert_eq!(mask_count, result.visible_indices.len());

        for &i in &result.visible_indices {
            assert!(result.visibility_mask[i]);
        }
    }
}
