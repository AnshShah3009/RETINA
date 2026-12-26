//! Finding planes, spheres and cylinders in a cloud with RANSAC.

use cv_core::{Error, PointCloud, Result};
use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

/// The kind of surface [`segment_shapes`] looks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeKind {
    Plane,
    Sphere,
    /// Needs a cloud with normals (their sign does not matter).
    Cylinder,
}

/// A surface found by [`segment_shapes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// The points `p` with `normal . p + d = 0`; `normal` has length 1.
    Plane {
        normal: Vector3<f32>,
        d: f32,
    },
    Sphere {
        center: Point3<f32>,
        radius: f32,
    },
    /// An infinite cylinder around the line through `point` along `axis`.
    /// `axis` has length 1, and `point` is the point of that line nearest to
    /// the centroid of the cloud.
    Cylinder {
        point: Point3<f32>,
        axis: Vector3<f32>,
        radius: f32,
    },
}

impl Shape {
    /// Distance from `p` to the surface.
    pub fn distance(&self, p: &Point3<f32>) -> f32 {
        match self {
            Shape::Plane { normal, d } => (normal.dot(&p.coords) + d).abs(),
            Shape::Sphere { center, radius } => ((p - center).norm() - radius).abs(),
            Shape::Cylinder {
                point,
                axis,
                radius,
            } => (axis.cross(&(p - point)).norm() - radius).abs(),
        }
    }
}

/// One surface and the points on it.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSegment {
    pub shape: Shape,
    /// Indices into the cloud, ascending. A point belongs to one segment only.
    pub inliers: Vec<usize>,
}

/// What [`segment_shapes`] looks for and when it stops.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSearch {
    pub kind: ShapeKind,
    /// A point nearer to the surface than this belongs to it.
    pub distance_threshold: f32,
    /// Stop after this many surfaces.
    pub max_shapes: usize,
    /// Stop when the best surface left has fewer points than this.
    pub min_inliers: usize,
    /// Accepted radii of spheres and cylinders, both ends included. On a flat
    /// or noisy cloud a sphere of huge radius is as good as a plane, so give an
    /// upper bound if you know one.
    pub radius_range: (f32, f32),
    /// Samples tried for each surface at most.
    pub max_iterations: usize,
    /// Stop sampling once the best surface was found with this probability.
    pub confidence: f64,
    /// The result depends only on the input and this seed, not on the number of
    /// threads.
    pub seed: u64,
}

impl ShapeSearch {
    /// A search for one surface: any radius, at least 10 points, up to 10 000
    /// samples, 0.999 confidence.
    pub fn new(kind: ShapeKind, distance_threshold: f32) -> Self {
        Self {
            kind,
            distance_threshold,
            max_shapes: 1,
            min_inliers: 10,
            radius_range: (0.0, f32::INFINITY),
            max_iterations: 10_000,
            confidence: 0.999,
            seed: 0,
        }
    }

    fn check(&self, pc: &PointCloud) -> Result<()> {
        let invalid = |what: String| Err(Error::InvalidInput(what));
        if !(self.distance_threshold > 0.0 && self.distance_threshold.is_finite()) {
            return invalid(format!(
                "distance threshold {} is not a positive number",
                self.distance_threshold
            ));
        }
        if !(self.confidence > 0.0 && self.confidence < 1.0) {
            return invalid(format!(
                "confidence {} is not between 0 and 1",
                self.confidence
            ));
        }
        let (low, high) = self.radius_range;
        if !(low >= 0.0 && low <= high) {
            return invalid(format!("radius range {low} to {high} is empty"));
        }
        if self.kind == ShapeKind::Cylinder {
            match &pc.normals {
                None => return invalid("finding cylinders needs a cloud with normals".into()),
                Some(n) if n.len() != pc.points.len() => {
                    return invalid(format!(
                        "{} normals for {} points",
                        n.len(),
                        pc.points.len()
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}

/// Find several planes, spheres or cylinders, one after the other.
///
/// Each round runs RANSAC on the points not yet assigned, refines the best
/// surface by least squares on its own points, and takes those points out. It
/// is what OpenCV 5's `SACSegmentation` does for planes and spheres, and
/// repeated calls of Open3D's `segment_plane`; neither finds cylinders.
///
/// A sample is scored by the sum of squared distances, cut off at the
/// threshold (MSAC), rather than by the bare number of points, which prefers a
/// surface that passes through the middle of them. The surfaces come back in
/// the order in which they were found, so roughly by falling size. Finding
/// fewer than `max_shapes`, or none, is not an error.
///
/// Points with a non-finite coordinate belong to no surface.
///
/// # Errors
///
/// [`Error::InvalidInput`] if the threshold is not positive, the confidence is
/// not between 0 and 1, the radius range is empty, or [`ShapeKind::Cylinder`]
/// is asked for on a cloud without one normal per point.
///
/// # Example
///
/// A floor and a wall:
///
/// ```
/// use cv_core::PointCloud;
/// use cv_pointcloud::{Shape, ShapeKind, ShapeSearch, segment_shapes};
/// use nalgebra::Point3;
///
/// let mut points = Vec::new();
/// for i in 0..20 {
///     for j in 0..20 {
///         let (a, b) = (i as f32 * 0.1, j as f32 * 0.1);
///         points.push(Point3::new(a, b, 0.0));
///         if j < 10 {
///             points.push(Point3::new(5.0, a, b + 1.0));
///         }
///     }
/// }
/// let search = ShapeSearch {
///     max_shapes: 2,
///     ..ShapeSearch::new(ShapeKind::Plane, 0.01)
/// };
/// let found = segment_shapes(&PointCloud::new(points), &search)?;
/// assert_eq!(found.len(), 2);
/// assert_eq!(found[0].inliers.len(), 400);
/// assert_eq!(found[1].inliers.len(), 200);
/// let Shape::Plane { normal, .. } = found[1].shape else { unreachable!() };
/// assert!(normal.x.abs() > 0.999);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn segment_shapes(pc: &PointCloud, search: &ShapeSearch) -> Result<Vec<ShapeSegment>> {
    search.check(pc)?;
    let mut left: Vec<usize> = (0..pc.points.len())
        .filter(|&i| pc.points[i].iter().all(|v| v.is_finite()))
        .collect();
    if left.is_empty() {
        return Ok(Vec::new());
    }

    // Work around the centroid: scores are taken in f32, which has too few
    // digits for a cloud in map coordinates.
    let sum = left
        .iter()
        .fold(Vector3::zeros(), |s, &i| s + pc.points[i].coords.cast());
    let origin: Vector3<f64> = sum / left.len() as f64;

    let mut found = Vec::new();
    while found.len() < search.max_shapes {
        let cloud = Remaining::new(pc, &left, &origin);
        // Mixing the round into the seed keeps rounds from repeating samples.
        let seed = search.seed.wrapping_add((found.len() as u64) << 32);
        let Some(model) = cloud.best_model(search, seed) else {
            break;
        };
        let on = cloud.on_surface(&model, search.distance_threshold);
        if on.iter().filter(|&&o| o).count() < search.min_inliers.max(1) {
            break;
        }
        let mut inliers = Vec::new();
        let mut rest = Vec::new();
        for (&i, on) in left.iter().zip(on) {
            if on { &mut inliers } else { &mut rest }.push(i);
        }
        left = rest;
        found.push(ShapeSegment {
            shape: model.shape(&origin),
            inliers,
        });
    }
    Ok(found)
}

/// A surface relative to the centroid, in `f64` for the least-squares steps.
#[derive(Debug, Clone, Copy)]
enum Model {
    Plane {
        n: Vector3<f64>,
        d: f64,
    },
    Sphere {
        c: Vector3<f64>,
        r: f64,
    },
    Cylinder {
        q: Vector3<f64>,
        a: Vector3<f64>,
        r: f64,
    },
}

impl Model {
    fn shape(&self, origin: &Vector3<f64>) -> Shape {
        match *self {
            Model::Plane { n, d } => Shape::Plane {
                normal: n.cast(),
                d: (d - n.dot(origin)) as f32,
            },
            Model::Sphere { c, r } => Shape::Sphere {
                center: Point3::from((c + origin).cast::<f32>()),
                radius: r as f32,
            },
            Model::Cylinder { q, a, r } => Shape::Cylinder {
                point: Point3::from((q + origin).cast::<f32>()),
                axis: a.cast(),
                radius: r as f32,
            },
        }
    }

    fn accepted(&self, (low, high): (f32, f32)) -> bool {
        match *self {
            Model::Plane { .. } => true,
            Model::Sphere { r, .. } | Model::Cylinder { r, .. } => {
                r >= low as f64 && r <= high as f64
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Score {
    /// Sum of squared distances, each cut off at the squared threshold.
    cost: f64,
    count: usize,
}

/// Lanes scored at once; the compiler turns the fixed-size loops into SIMD.
const LANES: usize = 16;

/// Samples drawn between two looks at the stopping rule.
const BATCH: usize = 64;

/// Refinement steps after a new best sample. Each lowers the cost, so this only
/// bounds the work.
const REFINE_STEPS: usize = 10;

/// The points no surface has claimed yet, relative to the centroid.
struct Remaining {
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    normals: Vec<Vector3<f64>>,
}

impl Remaining {
    fn new(pc: &PointCloud, left: &[usize], origin: &Vector3<f64>) -> Self {
        let axis = |a: usize| {
            left.iter()
                .map(|&i| (pc.points[i][a] as f64 - origin[a]) as f32)
                .collect()
        };
        let normals = pc.normals.as_ref().filter(|n| n.len() == pc.points.len());
        Self {
            x: axis(0),
            y: axis(1),
            z: axis(2),
            normals: normals
                .map(|n| left.iter().map(|&i| n[i].cast().normalize()).collect())
                .unwrap_or_default(),
        }
    }

    fn len(&self) -> usize {
        self.x.len()
    }

    fn at(&self, i: usize) -> Vector3<f64> {
        Vector3::new(self.x[i] as f64, self.y[i] as f64, self.z[i] as f64)
    }

    fn best_model(&self, search: &ShapeSearch, seed: u64) -> Option<Model> {
        let sample_size = match search.kind {
            ShapeKind::Plane => 3,
            ShapeKind::Sphere => 4,
            ShapeKind::Cylinder => 2,
        };
        if self.len() < sample_size {
            return None;
        }
        let mut best: Option<(Model, Score)> = None;
        let mut needed = search.max_iterations;
        let mut done = 0;
        while done < needed {
            let batch = done..(done + BATCH).min(needed);
            done = batch.end;
            // Every sample has its own generator, and ties go to the earlier
            // one, so the thread count cannot change the outcome.
            let candidate = batch
                .into_par_iter()
                .filter_map(|i| {
                    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(i as u64));
                    let model = self.sample(search.kind, sample_size, &mut rng)?;
                    let usable = model.accepted(search.radius_range);
                    usable.then(|| (i, model, self.score(&model, search.distance_threshold)))
                })
                .min_by(|a, b| a.2.cost.total_cmp(&b.2.cost).then(a.0.cmp(&b.0)));
            let Some((_, model, score)) = candidate else {
                continue;
            };
            if best.is_some_and(|(_, b)| b.cost <= score.cost) {
                continue;
            }
            let (model, score) = self.refine(model, score, search);
            let share = score.count as f64 / self.len() as f64;
            let miss = 1.0 - share.powi(sample_size as i32);
            // `miss` of 0 gives -inf / ln(0) = 0: every sample was good.
            let samples = (1.0 - search.confidence).ln() / miss.ln();
            needed = needed.min(samples.ceil().max(1.0) as usize);
            best = Some((model, score));
        }
        best.map(|(model, _)| model)
    }

    /// The surface through a random minimal sample, unless it is degenerate.
    fn sample(&self, kind: ShapeKind, size: usize, rng: &mut StdRng) -> Option<Model> {
        let mut picked = [usize::MAX; 4];
        for k in 0..size {
            picked[k] = loop {
                let i = rng.random_range(0..self.len());
                if !picked[..k].contains(&i) {
                    break i;
                }
            };
        }
        let p = picked.map(|i| {
            if i == usize::MAX {
                Vector3::zeros()
            } else {
                self.at(i)
            }
        });
        match kind {
            ShapeKind::Plane => {
                let (u, v) = (p[1] - p[0], p[2] - p[0]);
                let n = u.cross(&v);
                let length = n.norm();
                // Collinear or coincident points span no plane.
                (length > 1e-6 * u.norm() * v.norm()).then(|| {
                    let n = n / length;
                    Model::Plane {
                        n,
                        d: -n.dot(&p[0]),
                    }
                })
            }
            ShapeKind::Sphere => {
                // |p_i - c|^2 = |p_0 - c|^2 is linear in c - p_0.
                let rows = [p[1] - p[0], p[2] - p[0], p[3] - p[0]];
                let m = Matrix3::from_rows(&rows.map(|r| r.transpose()));
                let size: f64 = rows.iter().map(|r| r.norm()).product();
                if m.determinant().abs() <= 1e-6 * size {
                    return None; // Coplanar points.
                }
                let rhs = Vector3::from(rows.map(|r| 0.5 * r.norm_squared()));
                let c = m.lu().solve(&rhs)?;
                Some(Model::Sphere {
                    c: p[0] + c,
                    r: c.norm(),
                })
            }
            ShapeKind::Cylinder => {
                // Both normals point at the axis, so it is perpendicular to
                // them, and seen along it the two normal lines meet on it.
                let (n0, n1) = (self.normals[picked[0]], self.normals[picked[1]]);
                let a = n0.cross(&n1);
                let sine = a.norm();
                // NaN comes from a zero or non-finite normal.
                if sine.is_nan() || sine <= 1e-3 {
                    return None;
                }
                let a = a / sine;
                let along = (p[1] - p[0]).cross(&n1).dot(&a) / sine;
                let q = p[0] + n0 * along;
                let radius = |p: Vector3<f64>| a.cross(&(p - q)).norm();
                let r = 0.5 * (radius(p[0]) + radius(p[1]));
                Some(Model::Cylinder {
                    q: q - a * a.dot(&q),
                    a,
                    r,
                })
            }
        }
    }

    /// Runs `visit` with the squared distances of the points, 16 at a time.
    /// Missing lanes of the last block hold infinity.
    #[inline(always)]
    fn blocks(&self, distance: impl Fn(f32, f32, f32) -> f32, mut visit: impl FnMut([f32; LANES])) {
        let (xs, xr) = self.x.as_chunks::<LANES>();
        let (ys, yr) = self.y.as_chunks::<LANES>();
        let (zs, zr) = self.z.as_chunks::<LANES>();
        for ((x, y), z) in xs.iter().zip(ys).zip(zs) {
            let mut d = [0.0; LANES];
            for l in 0..LANES {
                let e = distance(x[l], y[l], z[l]);
                d[l] = e * e;
            }
            visit(d);
        }
        if !xr.is_empty() {
            let mut d = [f32::INFINITY; LANES];
            for l in 0..xr.len() {
                let e = distance(xr[l], yr[l], zr[l]);
                d[l] = e * e;
            }
            visit(d);
        }
    }

    fn visit_distances(&self, model: &Model, visit: impl FnMut([f32; LANES])) {
        match *model {
            Model::Plane { n, d } => {
                let (n, d) = (n.cast::<f32>(), d as f32);
                self.blocks(move |x, y, z| n.x * x + n.y * y + n.z * z + d, visit);
            }
            Model::Sphere { c, r } => {
                let (c, r) = (c.cast::<f32>(), r as f32);
                let distance = move |x: f32, y: f32, z: f32| {
                    let (x, y, z) = (x - c.x, y - c.y, z - c.z);
                    (x * x + y * y + z * z).sqrt() - r
                };
                self.blocks(distance, visit);
            }
            Model::Cylinder { q, a, r } => {
                let (q, a, r) = (q.cast::<f32>(), a.cast::<f32>(), r as f32);
                let distance = move |x: f32, y: f32, z: f32| {
                    let (x, y, z) = (x - q.x, y - q.y, z - q.z);
                    let (u, v, w) = (a.y * z - a.z * y, a.z * x - a.x * z, a.x * y - a.y * x);
                    (u * u + v * v + w * w).sqrt() - r
                };
                self.blocks(distance, visit);
            }
        }
    }

    fn score(&self, model: &Model, threshold: f32) -> Score {
        let limit = threshold * threshold;
        let mut count = [0u32; LANES];
        let mut cost = [0f64; LANES];
        self.visit_distances(model, |d| {
            for l in 0..LANES {
                let on = d[l] < limit;
                count[l] += on as u32;
                cost[l] += if on { d[l] } else { limit } as f64;
            }
        });
        Score {
            cost: cost.iter().sum(),
            count: count.iter().sum::<u32>() as usize,
        }
    }

    fn on_surface(&self, model: &Model, threshold: f32) -> Vec<bool> {
        let limit = threshold * threshold;
        let mut on = Vec::with_capacity(self.len() + LANES);
        self.visit_distances(model, |d| on.extend(d.map(|d| d < limit)));
        on.truncate(self.len());
        on
    }

    /// Least squares on the points of the surface, again as long as it helps.
    fn refine(&self, mut model: Model, mut score: Score, search: &ShapeSearch) -> (Model, Score) {
        for _ in 0..REFINE_STEPS {
            let points: Vec<Vector3<f64>> = self
                .on_surface(&model, search.distance_threshold)
                .iter()
                .enumerate()
                .filter(|&(_, &on)| on)
                .map(|(i, _)| self.at(i))
                .collect();
            let Some(next) = least_squares(&model, &points) else {
                break;
            };
            let next_score = self.score(&next, search.distance_threshold);
            if !next.accepted(search.radius_range) || next_score.cost >= score.cost {
                break;
            }
            (model, score) = (next, next_score);
        }
        (model, score)
    }
}

/// Normal and offset of the plane with the least sum of squared distances to
/// `points`; `None` for fewer than three, or if all are on a line.
pub(crate) fn fit_plane(points: &[Vector3<f64>]) -> Option<(Vector3<f64>, f64)> {
    if points.len() < 3 {
        return None;
    }
    let mean = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let spread = points.iter().fold(Matrix3::zeros(), |s, p| {
        let e = p - mean;
        s + e * e.transpose()
    });
    // The sum of the products of two eigenvalues: of points on a line, only one is
    // not zero. The limit is a width of 1e-6 of the length, as for the samples.
    let trace = spread.trace();
    let products = 0.5 * (trace * trace - spread.norm_squared());
    if products <= 1e-12 * trace * trace {
        return None;
    }
    let n = cv_math::linalg::min_eigenvector_3x3(&spread);
    Some((n, -n.dot(&mean)))
}

/// The surface of the same kind with the least sum of squared distances to
/// `points`, starting from `model`.
fn least_squares(model: &Model, points: &[Vector3<f64>]) -> Option<Model> {
    match *model {
        Model::Plane { .. } => {
            let (n, d) = fit_plane(points)?;
            Some(Model::Plane { n, d })
        }
        Model::Sphere { mut c, mut r } => {
            // Distance |p - c| - r; its derivative in c is minus the direction.
            for _ in 0..GAUSS_NEWTON_STEPS {
                let step = gauss_newton_step::<4>(points, |p| {
                    let e = p - c;
                    let length = e.norm();
                    let u = e / length;
                    (SVector::from([-u.x, -u.y, -u.z, -1.0]), length - r)
                })?;
                c += step.fixed_rows::<3>(0);
                r += step[3];
                if step.norm() <= 1e-12 * r.abs() {
                    break;
                }
            }
            Some(Model::Sphere { c, r })
        }
        Model::Cylinder {
            mut q,
            mut a,
            mut r,
        } => {
            // The axis moves and tilts along the two directions across it.
            for _ in 0..GAUSS_NEWTON_STEPS {
                let e1 = a.cross(&Vector3::ith(a.iamin(), 1.0)).normalize();
                let e2 = a.cross(&e1);
                let step = gauss_newton_step::<5>(points, |p| {
                    let v = p - q;
                    let h = v.dot(&a);
                    let w = v - a * h;
                    let length = w.norm();
                    let u = w / length;
                    let (u1, u2) = (u.dot(&e1), u.dot(&e2));
                    (
                        SVector::from([-u1, -u2, -h * u1, -h * u2, -1.0]),
                        length - r,
                    )
                })?;
                q += e1 * step[0] + e2 * step[1];
                a = (a + e1 * step[2] + e2 * step[3]).normalize();
                r += step[4];
                if step.norm() <= 1e-12 * r.abs() {
                    break;
                }
            }
            Some(Model::Cylinder {
                q: q - a * a.dot(&q),
                a,
                r,
            })
        }
    }
}

const GAUSS_NEWTON_STEPS: usize = 10;

/// Solves `(J^T J) step = -J^T e` for rows `(J, e)`. `None` if there are fewer
/// points than unknowns or they do not determine the surface.
fn gauss_newton_step<const N: usize>(
    points: &[Vector3<f64>],
    row: impl Fn(&Vector3<f64>) -> (SVector<f64, N>, f64),
) -> Option<SVector<f64, N>> {
    if points.len() < N {
        return None;
    }
    let mut h = SMatrix::<f64, N, N>::zeros();
    let mut g = SVector::<f64, N>::zeros();
    for p in points {
        let (j, e) = row(p);
        // Only a point exactly on the centre or axis has no direction.
        if j.iter().all(|v| v.is_finite()) {
            h += j * j.transpose();
            g -= j * e;
        }
    }
    let step = h.cholesky()?.solve(&g);
    step.iter().all(|v| v.is_finite()).then_some(step)
}
