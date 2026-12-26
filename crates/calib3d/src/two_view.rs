//! Geometry of a calibrated image pair: which motion model explains it, and the
//! relative pose when there is one.
//!
//! The essential matrix alone cannot answer that. When all points lie on one
//! plane, or the camera only turned, a homography explains the correspondences
//! just as well, the epipolar geometry is not unique, and a pose taken from it
//! can be far off while every residual is small. [`estimate_two_view_geometry`]
//! therefore fits an essential matrix, a homography and a rotation to the same
//! correspondences and compares how many each one explains.

use crate::Result;
use crate::essential::EssentialSolver;
use crate::robust_fit::samples_needed;
use cv_core::{CameraIntrinsics, Pose, skew_symmetric};
use nalgebra::{Matrix3, Point2, Rotation3, SMatrix, SVector, Vector2, Vector3};

/// The motion model that explains an image pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TwoViewModel {
    /// The camera moved and the points do not lie on one plane: the essential
    /// matrix is well determined.
    General,
    /// The camera moved, but (nearly) all points lie on one plane.
    Planar,
    /// The camera turned without a visible change of position. There is no
    /// baseline, so nothing can be triangulated from the pair.
    PureRotation,
}

/// Settings of [`estimate_two_view_geometry`].
#[derive(Debug, Clone, Copy)]
pub struct TwoViewConfig {
    /// Largest Sampson distance, in pixels, of an inlier of the essential
    /// matrix.
    pub epipolar_threshold_px: f64,
    /// Largest transfer error, in pixels, of an inlier of the homography and
    /// of the rotation. An error with two components instead of one needs 1.25
    /// times the epipolar threshold to keep the same share of good points.
    pub homography_threshold_px: f64,
    /// Upper limit on 5-point samples for the essential matrix. Sampling stops
    /// earlier once `confidence` is reached.
    pub essential_iterations: usize,
    /// Upper limit on 4-point samples for the homography, likewise.
    pub homography_iterations: usize,
    /// Wanted probability of having drawn at least one sample without outliers.
    pub confidence: f64,
    /// Pairs whose best model has fewer inliers than this have no geometry.
    pub min_inliers: usize,
    /// A model with fewer degrees of freedom is preferred when it explains at
    /// least this fraction of what the freer one does. COLMAP uses the same
    /// 0.8 for its homography test.
    pub max_simpler_model_ratio: f64,
    /// Seed of the sampler. The result is a function of the input and this
    /// value.
    pub seed: u64,
}

impl Default for TwoViewConfig {
    fn default() -> Self {
        Self {
            epipolar_threshold_px: 1.5,
            homography_threshold_px: 1.9,
            essential_iterations: 1000,
            homography_iterations: 1000,
            confidence: 0.999,
            min_inliers: 15,
            max_simpler_model_ratio: 0.8,
            seed: 0,
        }
    }
}

/// The geometry of an image pair, from [`estimate_two_view_geometry`].
#[derive(Debug, Clone)]
pub struct TwoViewGeometry {
    /// The model that explains the pair.
    pub model: TwoViewModel,
    /// Pose of the second camera, `x2 = R * x1 + t`, with `t` of length 1 (0
    /// for [`TwoViewModel::PureRotation`]).
    ///
    /// `None` when the correspondences do not decide it: the points of a plane
    /// admit two motions, and if both put (nearly) all of them in front of the
    /// cameras, choosing one would be a guess.
    pub pose: Option<Pose>,
    /// Correspondences explained by the chosen model, parallel to the input.
    pub inliers: Vec<bool>,
    /// Essential matrix in normalised coordinates, `x2' E x1 = 0`. It follows
    /// `pose` when that is known, and is not meaningful for a pure rotation.
    pub essential: Matrix3<f64>,
    /// Homography in pixels, `x2 ~ H x1`, when one could be fitted.
    pub homography: Option<Matrix3<f64>>,
    /// Number of correspondences the best essential matrix explains.
    pub essential_inliers: usize,
    /// Number of correspondences the best homography explains. The search ends
    /// early once a planar pair can be ruled out, so for
    /// [`TwoViewModel::General`] a better homography may exist.
    pub homography_inliers: usize,
    /// Number of correspondences the best rotation explains.
    pub rotation_inliers: usize,
}

/// One rotation, translation and plane normal that a homography can stem from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HomographyMotion {
    /// Rotation from the first camera to the second.
    pub rotation: Matrix3<f64>,
    /// Translation of the second camera divided by the distance of the plane
    /// from the first camera.
    pub translation: Vector3<f64>,
    /// Unit normal of the plane in the first camera's frame (zero when the
    /// homography is a pure rotation, which has no plane).
    pub normal: Vector3<f64>,
}

/// Decompose a homography between two views of a plane into camera motions.
///
/// `homography` maps pixels of the first view to pixels of the second, both
/// taken with `intrinsics`: `H ~ K (R + t n') K^-1`. As with
/// `cv2.decomposeHomographyMat` there are four solutions in general, two pairs
/// that differ in the sign of `t` and `n`; requiring the points to be in front
/// of the camera (`n . x > 0`) leaves at most two. A pure rotation gives one.
///
/// Follows section 5.3 of Ma, Soatto, Kosecka and Sastry, *An Invitation to 3-D
/// Vision*.
///
/// # Errors
///
/// `InvalidInput` when the homography or the intrinsics are singular or not
/// finite.
///
/// # Example
///
/// ```
/// use cv_calib3d::two_view::decompose_homography;
/// use cv_core::CameraIntrinsics;
/// use nalgebra::{Matrix3, Vector3};
///
/// // A camera that moves 0.2 plane distances to the right of a wall.
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let motion = Vector3::new(-0.2, 0.0, 0.0) * Vector3::new(0.0, 0.0, 1.0).transpose();
/// let h = k.matrix() * (Matrix3::identity() + motion) * k.matrix().try_inverse().unwrap();
/// let solutions = decompose_homography(&h, &k)?;
/// assert!(
///     solutions
///         .iter()
///         .any(|m| (m.translation - Vector3::new(-0.2, 0.0, 0.0)).norm() < 1e-9)
/// );
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn decompose_homography(
    homography: &Matrix3<f64>,
    intrinsics: &CameraIntrinsics,
) -> Result<Vec<HomographyMotion>> {
    let k_inv = inverse_intrinsics(intrinsics)?;
    decompose_normalized(&(k_inv * homography * intrinsics.matrix())).ok_or_else(|| {
        cv_core::Error::InvalidInput("decompose_homography: singular or non-finite matrix".into())
    })
}

/// The motions that put a plane with these points in front of the camera, as
/// `cv2.filterHomographyDecompByVisibleRefpoints` finds them.
///
/// `points` are pixels of the first view that belong to the plane. Of the four
/// solutions of [`decompose_homography`] one or two remain; they are kept if
/// every point agrees, so the points must not contain outliers. A motion without
/// a plane, a pure rotation, stays.
///
/// # Errors
///
/// `InvalidInput` when the intrinsics are singular.
///
/// # Example
///
/// ```
/// use cv_calib3d::two_view::{decompose_homography, visible_homography_motions};
/// use cv_core::CameraIntrinsics;
/// use nalgebra::{Matrix3, Point2, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let motion = Vector3::new(-0.2, 0.0, 0.0) * Vector3::new(0.0, 0.0, 1.0).transpose();
/// let h = k.matrix() * (Matrix3::identity() + motion) * k.matrix().try_inverse().unwrap();
/// let corners = [[0.0, 0.0], [639.0, 0.0], [0.0, 479.0], [639.0, 479.0]].map(Point2::from);
/// let visible = visible_homography_motions(&decompose_homography(&h, &k)?, &corners, &k)?;
/// assert!(visible.iter().all(|m| m.normal.z > 0.0));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn visible_homography_motions(
    motions: &[HomographyMotion],
    points: &[Point2<f64>],
    intrinsics: &CameraIntrinsics,
) -> Result<Vec<HomographyMotion>> {
    let to_ray = inverse_intrinsics(intrinsics)?;
    let sees = |m: &&HomographyMotion| {
        // The depth of a point is the distance of the plane over `n . ray`.
        let normal = to_ray.tr_mul(&m.normal);
        m.normal == Vector3::zeros() || points.iter().all(|p| normal.dot(&p.to_homogeneous()) > 0.0)
    };
    Ok(motions.iter().filter(sees).copied().collect())
}

/// [`decompose_homography`] in normalised coordinates.
fn decompose_normalized(h: &Matrix3<f64>) -> Option<Vec<HomographyMotion>> {
    // The SVD does not terminate on NaN.
    if !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    // `H` is known up to scale. That of its entries keeps the determinant from
    // overflowing to infinity or NaN.
    let h = &(h / h.amax().max(f64::MIN_POSITIVE));
    // The middle singular value of `R + t n'` is 1, and its determinant is
    // positive when both cameras see the same side.
    let mut svd = h.svd(false, true);
    svd.sort_by_singular_values();
    let scale = svd.singular_values[1];
    if svd.singular_values[2] <= 1e-12 * svd.singular_values[0] {
        return None;
    }
    let h = h * (h.determinant().signum() / scale);
    let v = svd.v_t?.transpose();
    let s1 = (svd.singular_values[0] / scale).powi(2);
    let s3 = (svd.singular_values[2] / scale).powi(2);
    // All singular values equal: a rotation.
    if s1 - s3 < 1e-9 {
        return Some(vec![HomographyMotion {
            rotation: nearest_rotation(&h)?,
            translation: Vector3::zeros(),
            normal: Vector3::zeros(),
        }]);
    }

    let (v1, v2, v3) = (v.column(0), v.column(1), v.column(2));
    let a = ((1.0 - s3).max(0.0) / (s1 - s3)).sqrt();
    let b = ((s1 - 1.0).max(0.0) / (s1 - s3)).sqrt();
    let mut out = Vec::with_capacity(4);
    for u in [v1 * a + v3 * b, v1 * a - v3 * b] {
        // `v2` and `u` span a plane through the origin that H only rotates.
        let normal = v2.cross(&u);
        let (hv, hu) = (h * v2, h * u);
        let from = Matrix3::from_columns(&[v2.into_owned(), u, normal]);
        let to = Matrix3::from_columns(&[hv, hu, hv.cross(&hu)]);
        let rotation = nearest_rotation(&(to * from.transpose()))?;
        let translation = (h - rotation) * normal;
        for sign in [1.0, -1.0] {
            out.push(HomographyMotion {
                rotation,
                translation: translation * sign,
                normal: normal * sign,
            });
        }
    }
    Some(out)
}

/// Estimate the geometry of a calibrated image pair from correspondences that
/// may contain outliers.
///
/// An essential matrix is fitted with the 5-point solver inside RANSAC, and a
/// homography with 4 points; both are scored with a truncated squared error and
/// polished on their inliers whenever they improve. If the homography explains
/// nearly as much as the essential matrix, the pair is planar or a rotation, and
/// a rotation fitted to the same points tells the two apart.
///
/// For a planar pair the poses that the homography allows compete with the one
/// from the essential matrix on all correspondences, so that a few points off
/// the plane are enough to decide.
///
/// Points so far off the image that no camera could see them are never inliers.
///
/// The result is deterministic. `Ok(None)` means that no model reaches
/// [`TwoViewConfig::min_inliers`].
///
/// # Errors
///
/// `InvalidInput` when the two lists differ in length, a coordinate is not
/// finite, or the intrinsics are singular.
///
/// # Example
///
/// ```
/// use cv_calib3d::two_view::{TwoViewConfig, TwoViewModel, estimate_two_view_geometry};
/// use cv_core::CameraIntrinsics;
/// use nalgebra::{Point2, Vector3};
///
/// // A camera that moves to the right in front of 40 scattered points.
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let points: Vec<Vector3<f64>> = (0..40)
///     .map(|i| {
///         let i = i as f64;
///         Vector3::new((1.7 * i).sin(), 0.8 * (2.9 * i).cos(), 4.0 + (0.6 * i).sin())
///     })
///     .collect();
/// let project = |p: &Vector3<f64>, x: f64| {
///     Point2::new(500.0 * (p.x - x) / p.z + 320.0, 500.0 * p.y / p.z + 240.0)
/// };
/// let first: Vec<_> = points.iter().map(|p| project(p, 0.0)).collect();
/// let second: Vec<_> = points.iter().map(|p| project(p, 0.5)).collect();
///
/// let geometry = estimate_two_view_geometry(&first, &second, &k, &k, &TwoViewConfig::default())?
///     .expect("exact correspondences");
/// assert_eq!(geometry.model, TwoViewModel::General);
/// let direction = geometry.pose.expect("a well determined pose").translation;
/// assert!((direction - Vector3::new(-1.0, 0.0, 0.0)).norm() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn estimate_two_view_geometry(
    points1: &[Point2<f64>],
    points2: &[Point2<f64>],
    intrinsics1: &CameraIntrinsics,
    intrinsics2: &CameraIntrinsics,
    config: &TwoViewConfig,
) -> Result<Option<TwoViewGeometry>> {
    if points1.len() != points2.len() {
        return Err(cv_core::Error::InvalidInput(format!(
            "estimate_two_view_geometry: {} points against {}",
            points1.len(),
            points2.len()
        )));
    }
    if points1
        .iter()
        .chain(points2)
        .any(|p| !(p.x.is_finite() && p.y.is_finite()))
    {
        return Err(cv_core::Error::InvalidInput(
            "estimate_two_view_geometry: a point is not finite".into(),
        ));
    }
    let k1_inv = inverse_intrinsics(intrinsics1)?;
    let k2_inv = inverse_intrinsics(intrinsics2)?;
    let visible = |(a, b): (&Point2<f64>, &Point2<f64>)| {
        [(k1_inv, a), (k2_inv, b)].iter().all(|(k_inv, p)| {
            let v = k_inv * Vector3::new(p.x, p.y, 1.0);
            v.x.abs().max(v.y.abs()) <= MAX_TANGENT * v.z.abs()
        })
    };
    let is_visible: Vec<bool> = points1.iter().zip(points2).map(visible).collect();
    if is_visible.contains(&false) {
        let only = |points: &[Point2<f64>]| -> Vec<Point2<f64>> {
            let kept = points.iter().zip(&is_visible).filter(|&(_, &kept)| kept);
            kept.map(|(p, _)| *p).collect()
        };
        let (first, second) = (only(points1), only(points2));
        let found = estimate_two_view_geometry(&first, &second, intrinsics1, intrinsics2, config)?;
        return Ok(found.map(|mut geometry| {
            let mut inliers = geometry.inliers.into_iter();
            geometry.inliers = is_visible
                .iter()
                .map(|&kept| kept && inliers.next() == Some(true))
                .collect();
            geometry
        }));
    }
    let normalize = |k_inv: &Matrix3<f64>, p: &Point2<f64>| {
        let v = k_inv * Vector3::new(p.x, p.y, 1.0);
        Vector2::new(v.x / v.z, v.y / v.z)
    };
    let pairs: Vec<Pair> = points1
        .iter()
        .zip(points2)
        .map(|(a, b)| (normalize(&k1_inv, a), normalize(&k2_inv, b)))
        .collect();
    let min_inliers = config.min_inliers.max(5);
    if pairs.len() < min_inliers {
        return Ok(None);
    }

    let focal = 0.25 * (intrinsics1.fx + intrinsics1.fy + intrinsics2.fx + intrinsics2.fy).abs();
    let squared = |px: f64| (px / focal).powi(2);
    let epipolar = squared(config.epipolar_threshold_px);
    let transfer = squared(config.homography_threshold_px);

    let motion = ransac_motion(&pairs, epipolar, min_inliers, config);
    let count = |mask: &[bool]| mask.iter().filter(|&&m| m).count();
    let essential_mask = motion.map(|m| epipolar_inliers(&m.essential(), &pairs, epipolar));
    let essential_inliers = essential_mask.as_deref().map_or(0, count);
    let ratio = config.max_simpler_model_ratio;
    // A homography with fewer inliers than this changes nothing below.
    let wanted = ((ratio * essential_inliers as f64) as usize).clamp(min_inliers, pairs.len());
    let homography = ransac_homography(&pairs, transfer, wanted, config);
    let homography_mask = homography.map(|h| transfer_inliers(&h, &pairs, transfer));
    let homography_inliers = homography_mask.as_deref().map_or(0, count);
    let strongest = essential_inliers.max(homography_inliers);
    if strongest < min_inliers {
        return Ok(None);
    }

    let mut geometry = TwoViewGeometry {
        model: TwoViewModel::General,
        pose: None,
        inliers: essential_mask.unwrap_or_else(|| vec![false; pairs.len()]),
        essential: motion.map_or_else(Matrix3::zeros, |m| m.essential()),
        homography: homography.map(|h| intrinsics2.matrix() * h * k1_inv),
        essential_inliers,
        homography_inliers,
        rotation_inliers: 0,
    };

    if let (Some(h), Some(mask)) = (homography, homography_mask)
        && homography_inliers as f64 >= ratio * essential_inliers as f64
    {
        let rotation = fit_rotation(&h, &pairs, &mask, transfer);
        let rotation_mask = rotation.map(|r| transfer_inliers(&r, &pairs, transfer));
        geometry.rotation_inliers = rotation_mask.as_deref().map_or(0, count);
        if let Some(r) = rotation
            && geometry.rotation_inliers as f64 >= ratio * strongest as f64
        {
            geometry.model = TwoViewModel::PureRotation;
            geometry.pose = Some(Pose::new(r, Vector3::zeros()));
            geometry.inliers = mask;
            return Ok(Some(geometry));
        }

        geometry.model = TwoViewModel::Planar;
        match planar_motion(&h, motion, &pairs, &mask, epipolar) {
            Some(m) => {
                geometry.essential = m.essential();
                geometry.pose = Some(m.pose());
                geometry.inliers = pairs
                    .iter()
                    .zip(epipolar_inliers(&geometry.essential, &pairs, epipolar))
                    .map(|(pair, inlier)| inlier && m.in_front(pair) != Some(false))
                    .collect();
            }
            // The homography maps points to points, so it is the stricter
            // filter while the epipolar lines are unknown.
            None => geometry.inliers = mask,
        }
        return Ok(Some(geometry));
    }

    geometry.pose = motion
        .and_then(|m| m.most_in_front(&pairs, &geometry.inliers))
        .map(|m| m.pose());
    Ok(Some(geometry))
}

/// Tangent of the largest angle between the optical axis and what a pinhole camera
/// can see: one millionth of a radian short of a right angle.
const MAX_TANGENT: f64 = 1e6;

/// A correspondence in normalised image coordinates.
pub(crate) type Pair = (Vector2<f64>, Vector2<f64>);

fn inverse_intrinsics(intrinsics: &CameraIntrinsics) -> Result<Matrix3<f64>> {
    intrinsics
        .try_inverse_matrix()
        .filter(|m| m.iter().all(|v| v.is_finite()))
        .ok_or_else(|| {
            cv_core::Error::InvalidInput(format!(
                "camera intrinsics are singular (fx={}, fy={})",
                intrinsics.fx, intrinsics.fy
            ))
        })
}

/// The rotation closest to `m` in the Frobenius norm.
fn nearest_rotation(m: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    let svd = m.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let sign = (u * v_t).determinant().signum();
    Some(u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * v_t)
}

/// A relative pose with a translation of length 1.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Motion {
    r: Matrix3<f64>,
    t: Vector3<f64>,
}

impl Motion {
    pub(crate) fn essential(&self) -> Matrix3<f64> {
        skew_symmetric(&self.t) * self.r
    }

    pub(crate) fn pose(&self) -> Pose {
        Pose::new(self.r, self.t)
    }

    /// Whether the point seen at `pair` lies in front of both cameras, or `None`
    /// when its rays are too close to parallel to tell.
    fn in_front(&self, (a, b): &Pair) -> Option<bool> {
        // Depths from `z2 b = z1 R a + t`, crossed with either ray.
        let a = self.r * a.push(1.0);
        let b = b.push(1.0);
        let normal = b.cross(&a);
        let parallax = normal.norm_squared() / (a.norm_squared() * b.norm_squared());
        // One milliradian, the size of the noise: below it the sign is random.
        if parallax < 1e-6 {
            return None;
        }
        let z1 = -b.cross(&self.t).dot(&normal);
        let z2 = self.t.cross(&a).dot(&normal);
        Some(z1 > 0.0 && z2 > 0.0)
    }

    /// The four motions with this motion's essential matrix.
    fn twins(&self) -> [Motion; 4] {
        // The other rotation is half a turn about the baseline further.
        let half_turn = 2.0 * self.t * self.t.transpose() - Matrix3::identity();
        let other = half_turn * self.r;
        let of = |r, t| Motion { r, t };
        [
            of(self.r, self.t),
            of(self.r, -self.t),
            of(other, self.t),
            of(other, -self.t),
        ]
    }

    /// The twin that puts most of the inliers in front of both cameras, if that
    /// is the majority of those that can tell.
    fn most_in_front(&self, pairs: &[Pair], inliers: &[bool]) -> Option<Motion> {
        let mut best = None;
        let mut best_count = 0usize;
        for twin in self.twins() {
            let (mut front, mut known) = (0usize, 0usize);
            for (pair, _) in pairs.iter().zip(inliers).filter(|&(_, &inlier)| inlier) {
                if let Some(yes) = twin.in_front(pair) {
                    known += 1;
                    front += usize::from(yes);
                }
            }
            if front > best_count && 2 * front > known {
                best_count = front;
                best = Some(twin);
            }
        }
        best
    }

    /// Minimise the Sampson distance of the pairs within `threshold` over the
    /// five degrees of freedom of the motion.
    ///
    /// Unlike a linear 8-point fit this has no degenerate answer on a plane: it
    /// starts at a valid motion and stays on the manifold.
    pub(crate) fn refine(self, pairs: &[Pair], threshold: f64) -> Motion {
        let mut best = self;
        let mut best_cost = epipolar_cost(&best.essential(), pairs, threshold, f64::INFINITY);
        let mut damping = 1e-6;
        for _ in 0..10 {
            // Two directions perpendicular to the translation.
            let helper = if best.t.x.abs() < 0.6 {
                Vector3::x()
            } else {
                Vector3::y()
            };
            let u = best.t.cross(&helper).normalize();
            let v = best.t.cross(&u);
            let e = best.essential();
            let mut jtj = SMatrix::<f64, 5, 5>::zeros();
            let mut jtr = SVector::<f64, 5>::zeros();
            for (a, b) in pairs {
                let (x1, x2) = (a.push(1.0), b.push(1.0));
                let (value, weight) = epipolar_residual(&e, &x1, &x2);
                // Also skips the NaN of a match far outside every image.
                let error = value * value * weight;
                if error.is_nan() || error > threshold {
                    continue;
                }
                // d(x2' [t] R x1).
                let ray = best.r * x1;
                let turned = x2.cross(&best.t);
                let mut to_t = ray.cross(&x2);
                let mut to_r = ray.cross(&turned);
                // The denominator moves too: half the derivative of its square.
                let l2 = best.t.cross(&ray);
                let l2 = Vector3::new(l2.x, l2.y, 0.0);
                let l1 = best.r.tr_mul(&turned);
                let l1 = best.r * Vector3::new(l1.x, l1.y, 0.0);
                let relative = value * weight;
                to_t -= (ray.cross(&l2) + l1.cross(&x2)) * relative;
                to_r -= (ray.cross(&l2.cross(&best.t)) - turned.cross(&l1)) * relative;
                let j = SVector::<f64, 5>::new(to_r.x, to_r.y, to_r.z, to_t.dot(&u), to_t.dot(&v));
                jtj.syger(weight, &j, &j, 1.0);
                jtr.axpy(weight * value, &j, 1.0);
            }
            jtj.fill_upper_triangle_with_lower_triangle();
            for i in 0..5 {
                jtj[(i, i)] *= 1.0 + damping;
            }
            let Some(step) = jtj.cholesky().map(|c| c.solve(&-jtr)) else {
                break;
            };
            let candidate = Motion {
                r: Rotation3::new(Vector3::new(step[0], step[1], step[2])).into_inner() * best.r,
                t: (best.t + u * step[3] + v * step[4]).normalize(),
            };
            let cost = epipolar_cost(&candidate.essential(), pairs, threshold, f64::INFINITY);
            if cost < best_cost {
                let done = best_cost - cost < 1e-9 * best_cost;
                best = candidate;
                best_cost = cost;
                damping = (damping * 0.1).max(1e-12);
                if done {
                    break;
                }
            } else if damping > 1.0 {
                break;
            } else {
                damping *= 100.0;
            }
        }
        best
    }
}

/// `x2' E x1` and the weight that turns its square into the Sampson distance.
#[inline]
fn epipolar_residual(e: &Matrix3<f64>, x1: &Vector3<f64>, x2: &Vector3<f64>) -> (f64, f64) {
    let l2 = e * x1;
    let l1 = e.tr_mul(x2);
    let norm = l2.x * l2.x + l2.y * l2.y + l1.x * l1.x + l1.y * l1.y;
    (x2.dot(&l2), 1.0 / norm.max(1e-30))
}

/// Sum of squared Sampson distances, each limited to `threshold`. Stops once it
/// passes `limit`.
fn epipolar_cost(e: &Matrix3<f64>, pairs: &[Pair], threshold: f64, limit: f64) -> f64 {
    let mut cost = 0.0;
    for (a, b) in pairs {
        let (value, weight) = epipolar_residual(e, &a.push(1.0), &b.push(1.0));
        cost += (value * value * weight).min(threshold);
        if cost > limit {
            break;
        }
    }
    cost
}

fn epipolar_inliers(e: &Matrix3<f64>, pairs: &[Pair], threshold: f64) -> Vec<bool> {
    pairs
        .iter()
        .map(|(a, b)| {
            let (value, weight) = epipolar_residual(e, &a.push(1.0), &b.push(1.0));
            value * value * weight <= threshold
        })
        .collect()
}

/// Mean squared transfer error of a pair in both directions.
#[inline]
fn transfer_error(h: &Matrix3<f64>, h_inv: &Matrix3<f64>, (a, b): &Pair) -> f64 {
    let one_way = |m: &Matrix3<f64>, from: &Vector2<f64>, to: &Vector2<f64>| {
        let p = m * from.push(1.0);
        if p.z.abs() < 1e-12 {
            return f64::INFINITY;
        }
        (p.xy() / p.z - to).norm_squared()
    };
    0.5 * (one_way(h, a, b) + one_way(h_inv, b, a))
}

fn transfer_cost(h: &Matrix3<f64>, pairs: &[Pair], threshold: f64, limit: f64) -> f64 {
    let Some(inverse) = h.try_inverse() else {
        return f64::INFINITY;
    };
    let mut cost = 0.0;
    for pair in pairs {
        cost += transfer_error(h, &inverse, pair).min(threshold);
        if cost > limit {
            break;
        }
    }
    cost
}

fn transfer_inliers(h: &Matrix3<f64>, pairs: &[Pair], threshold: f64) -> Vec<bool> {
    let Some(inverse) = h.try_inverse() else {
        return vec![false; pairs.len()];
    };
    pairs
        .iter()
        .map(|pair| transfer_error(h, &inverse, pair) <= threshold)
        .collect()
}

/// Deterministic sampler of distinct indices.
struct Sampler(u64);

impl Sampler {
    fn draw<const K: usize>(&mut self, n: usize) -> [usize; K] {
        let mut out = [0usize; K];
        for i in 0..K {
            // Draw from the n - i values not taken yet, then step over the
            // taken ones in ascending order. Needs no retry.
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut index = ((self.0 >> 33) as usize) % (n - i);
            let mut taken = out;
            taken[..i].sort_unstable();
            for &t in &taken[..i] {
                index += usize::from(index >= t);
            }
            out[i] = index;
        }
        out
    }
}

/// Unrefined models of [`ransac_motion`] that are refined at the end.
const FINALISTS: usize = 10;

/// Samples that are drawn beyond those that yield one without an outlier. If nearly all
/// points have to be inliers, the latter are a handful, and a model from five noisy points
/// often misses one of the others.
const SPARE_SAMPLES: f64 = 100.0;

/// RANSAC over 5-point samples, with a refinement of every new best model and,
/// at the end, of the best unrefined ones.
///
/// A sample without outliers comes early, but five noisy points fix a short or
/// forward motion badly, and the refinement of one such model often ends at a
/// local minimum. The refined model is then ahead of every unrefined one, better
/// starts among them included, so those have to be tried as well.
///
/// It stops once a model with `wanted_inliers` would have been found, with
/// [`SPARE_SAMPLES`] for five points that are noisy.
fn ransac_motion(
    pairs: &[Pair],
    threshold: f64,
    wanted_inliers: usize,
    config: &TwoViewConfig,
) -> Option<Motion> {
    let n = pairs.len();
    if n < 5 {
        return None;
    }
    let mut sampler = Sampler(config.seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut best: Option<Motion> = None;
    let mut best_cost = f64::INFINITY;
    // Ascending by cost.
    let mut finalists: Vec<(f64, Matrix3<f64>)> = Vec::with_capacity(FINALISTS + 1);
    let mut try_model = |e: &Matrix3<f64>| {
        let refined = motion_from_essential(e)?.refine(pairs, threshold);
        let cost = epipolar_cost(&refined.essential(), pairs, threshold, best_cost);
        if cost < best_cost {
            best_cost = cost;
            best = Some(refined);
            return Some(refined);
        }
        None
    };
    let clean = samples_needed(wanted_inliers as f64 / n as f64, 5, config.confidence);
    let most = (SPARE_SAMPLES + 3.0 * clean).min(config.essential_iterations as f64);
    let mut needed = most;
    let mut iteration = 0usize;
    while (iteration as f64) < needed {
        iteration += 1;
        let sample: [usize; 5] = sampler.draw(n);
        let a = sample.map(|i| [pairs[i].0.x, pairs[i].0.y]);
        let b = sample.map(|i| [pairs[i].1.x, pairs[i].1.y]);
        let Ok(candidates) = EssentialSolver::estimate_5point(&a, &b) else {
            continue;
        };
        let mut improved = None;
        for e in candidates {
            let limit = match finalists.get(FINALISTS - 1) {
                Some((worst, _)) => *worst,
                None => f64::INFINITY,
            };
            let cost = epipolar_cost(&e, pairs, threshold, limit);
            if cost < limit {
                let at = finalists.partition_point(|(c, _)| *c <= cost);
                finalists.insert(at, (cost, e));
                finalists.truncate(FINALISTS);
                if at == 0 {
                    improved = Some(e);
                }
            }
        }
        let Some(refined) = improved.and_then(|e| try_model(&e)) else {
            continue;
        };
        let inliers = epipolar_inliers(&refined.essential(), pairs, threshold)
            .iter()
            .filter(|&&m| m)
            .count();
        needed = samples_needed(inliers as f64 / n as f64, 5, config.confidence).min(most);
    }
    for (_, e) in &finalists {
        try_model(e);
    }
    best
}

/// One of the four motions of an essential matrix.
pub(crate) fn motion_from_essential(e: &Matrix3<f64>) -> Option<Motion> {
    if !e.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut svd = e.svd(true, true);
    svd.sort_by_singular_values();
    let (u, v_t) = (svd.u?, svd.v_t?);
    let w = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let r = u * w * v_t;
    Some(Motion {
        r: r * r.determinant().signum(),
        t: u.column(2).into_owned(),
    })
}

/// RANSAC over 4-point samples, with refits of every new best model.
///
/// It stops once a homography with `wanted_inliers` would have been found.
fn ransac_homography(
    pairs: &[Pair],
    threshold: f64,
    wanted_inliers: usize,
    config: &TwoViewConfig,
) -> Option<Matrix3<f64>> {
    let n = pairs.len();
    if n < 4 {
        return None;
    }
    let solve = |indices: &mut dyn Iterator<Item = usize>| {
        let (a, b): (Vec<[f64; 2]>, Vec<[f64; 2]>) = indices
            .map(|i| {
                let (a, b) = &pairs[i];
                ([a.x, a.y], [b.x, b.y])
            })
            .unzip();
        crate::dlt::solve_dlt_homography(&a, &b)
    };
    let mut sampler = Sampler(config.seed ^ 0xd1b5_4a32_d192_ed03);
    let mut best: Option<Matrix3<f64>> = None;
    let mut best_cost = f64::INFINITY;
    let mut needed = samples_needed(wanted_inliers as f64 / n as f64, 4, config.confidence);
    let mut iteration = 0usize;
    while (iteration as f64) < needed.min(config.homography_iterations as f64) {
        iteration += 1;
        let sample: [usize; 4] = sampler.draw(n);
        let Some(h) = solve(&mut sample.into_iter()) else {
            continue;
        };
        let cost = transfer_cost(&h, pairs, threshold, best_cost);
        if cost >= best_cost {
            continue;
        }
        best_cost = cost;
        // Four close points extrapolate badly. Refits that start from a wider
        // band and tighten it recover the points a first model misses.
        let mut model = h;
        let mut refit = h;
        for band in [16.0, 4.0, 1.0, 1.0] {
            let mask = transfer_inliers(&refit, pairs, band * threshold);
            let Some(next) = solve(&mut (0..n).filter(|&i| mask[i])) else {
                break;
            };
            refit = next;
            let cost = transfer_cost(&refit, pairs, threshold, best_cost);
            if cost < best_cost {
                best_cost = cost;
                model = refit;
            }
        }
        best = Some(model);
        let inliers = transfer_inliers(&model, pairs, threshold)
            .iter()
            .filter(|&&m| m)
            .count();
        needed = needed.min(samples_needed(
            inliers as f64 / n as f64,
            4,
            config.confidence,
        ));
    }
    best
}

/// The rotation that best maps the first rays onto the second, starting from
/// the inliers of a homography and iterating on its own.
fn fit_rotation(
    h: &Matrix3<f64>,
    pairs: &[Pair],
    inliers: &[bool],
    threshold: f64,
) -> Option<Matrix3<f64>> {
    let kabsch = |mask: &[bool]| {
        let mut moment = Matrix3::zeros();
        for ((a, b), _) in pairs.iter().zip(mask).filter(|&(_, &m)| m) {
            moment += b.push(1.0).normalize() * a.push(1.0).normalize().transpose();
        }
        nearest_rotation(&moment)
    };
    let mut best = nearest_rotation(&(h * h.determinant().signum()))?;
    let mut best_cost = transfer_cost(&best, pairs, threshold, f64::INFINITY);
    let mut mask = inliers.to_vec();
    for _ in 0..5 {
        let r = kabsch(&mask)?;
        let cost = transfer_cost(&r, pairs, threshold, f64::INFINITY);
        if cost < best_cost {
            best_cost = cost;
            best = r;
        }
        let next = transfer_inliers(&r, pairs, threshold);
        if next == mask || next.iter().filter(|&&m| m).count() < 3 {
            break;
        }
        mask = next;
    }
    Some(best)
}

/// How much of a planar pair the runner-up motion may explain, compared with
/// the winner, before the pair counts as ambiguous.
const PLANAR_AMBIGUITY: f64 = 0.9;

/// The motion behind a planar pair, or `None` when two motions explain it.
fn planar_motion(
    h: &Matrix3<f64>,
    from_essential: Option<Motion>,
    pairs: &[Pair],
    on_plane: &[bool],
    threshold: f64,
) -> Option<Motion> {
    let mut candidates: Vec<Motion> = decompose_normalized(h)?
        .into_iter()
        .filter(|m| m.translation.norm() > 1e-9)
        .map(|m| Motion {
            r: m.rotation,
            t: m.translation.normalize(),
        })
        .collect();
    candidates.extend(from_essential.and_then(|m| m.most_in_front(pairs, on_plane)));

    // Support: 1 for a perfect fit down to 0 at the threshold, for points that
    // are not behind a camera.
    let support = |m: &Motion| {
        let e = m.essential();
        pairs
            .iter()
            .filter(|pair| m.in_front(pair) != Some(false))
            .map(|(a, b)| {
                let (value, weight) = epipolar_residual(&e, &a.push(1.0), &b.push(1.0));
                (1.0 - value * value * weight / threshold).max(0.0)
            })
            .sum::<f64>()
    };
    let mut scored: Vec<(f64, Motion)> = candidates
        .into_iter()
        .map(|m| {
            let refined = m.refine(pairs, threshold);
            (support(&refined), refined)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let &(best_support, best) = scored.first()?;
    // Closer than 3 degrees of turn and 15 degrees of direction, two candidates
    // are the same motion refined to neighbouring minima.
    let distinct = |m: &Motion| {
        let cos_turn = ((m.r.transpose() * best.r).trace() - 1.0) / 2.0;
        cos_turn < 3f64.to_radians().cos() || m.t.dot(&best.t) < 15f64.to_radians().cos()
    };
    let ambiguous = scored[1..]
        .iter()
        .any(|(s, m)| *s > PLANAR_AMBIGUITY * best_support && distinct(m));
    (best_support > 0.0 && !ambiguous).then_some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_distinct_in_range_and_reproducible() {
        let (mut a, mut b) = (Sampler(7), Sampler(7));
        let mut seen = [false; 8];
        for _ in 0..200 {
            let sample: [usize; 5] = a.draw(8);
            assert_eq!(sample, b.draw(8));
            let mut sorted = sample;
            sorted.sort_unstable();
            assert!(sorted.windows(2).all(|w| w[0] < w[1]), "{sample:?}");
            for i in sample {
                seen[i] = true;
            }
        }
        assert_eq!(seen, [true; 8]);
        // As many as there are: every index once.
        let mut all: [usize; 5] = a.draw(5);
        all.sort_unstable();
        assert_eq!(all, [0, 1, 2, 3, 4]);
    }

    /// Pairs from a short sideways and from a forward motion, 0.5 px of noise at
    /// a focal length of 517, a fifth of them wrong. The search must not end at a
    /// worse minimum than the one next to the true motion. If only every new best
    /// model is refined, it does in 5 and in 7 of the 20 cases.
    #[test]
    fn a_weakly_determined_motion_is_not_left_at_a_local_minimum() {
        let threshold = (1.5f64 / 517.0).powi(2);
        for t in [[0.08, 0.01, -0.02], [0.02, 0.03, -0.3]] {
            let t = Vector3::from(t);
            let mut worse = 0;
            for seed in 0..20 {
                let mut random = Sampler(seed);
                let mut uniform = || random.draw::<1>(1 << 20)[0] as f64 / (1 << 20) as f64;
                let r = Rotation3::new(Vector3::new(0.05, -0.04, 0.06)).into_inner();
                let pairs: Vec<Pair> = (0..200)
                    .map(|i| {
                        let ray = Vector3::new(1.1 * uniform() - 0.55, 0.8 * uniform() - 0.4, 1.0);
                        let there = r * ray * (2.0 + 6.0 * uniform()) + t;
                        // The sum of twelve uniforms is close to a normal value.
                        let mut noisy = |x: f64| {
                            let normal = (0..12).map(|_| uniform()).sum::<f64>() - 6.0;
                            x + 0.5 / 517.0 * normal
                        };
                        let a = Vector2::new(noisy(ray.x), noisy(ray.y));
                        let b = Vector2::new(noisy(there.x / there.z), noisy(there.y / there.z));
                        if i % 5 == 0 {
                            (
                                a,
                                Vector2::new(1.1 * uniform() - 0.55, 0.8 * uniform() - 0.4),
                            )
                        } else {
                            (a, b)
                        }
                    })
                    .collect();
                let cost =
                    |m: &Motion| epipolar_cost(&m.essential(), &pairs, threshold, f64::INFINITY);
                let truth = Motion {
                    r,
                    t: t.normalize(),
                };
                let near_truth = truth.refine(&pairs, threshold);
                let config = TwoViewConfig::default();
                let found = ransac_motion(&pairs, threshold, config.min_inliers, &config).unwrap();
                worse += usize::from(cost(&found) > cost(&near_truth) + 0.5 * threshold);
            }
            assert!(worse <= 2, "{t:?}: {worse} of 20");
        }
    }

    /// `refine` ends where the cost has no slope, for close points and noise
    /// that leave the denominator of the distance far from constant.
    #[test]
    fn refinement_ends_at_a_minimum() {
        let truth = Motion {
            r: Rotation3::new(Vector3::new(0.05, -0.12, 0.08)).into_inner(),
            t: Vector3::new(0.6, 0.1, 0.75).normalize(),
        };
        let mut noise = Sampler(3);
        let mut jitter = || (noise.draw::<1>(1001)[0] as f64 - 500.0) * 2e-5;
        let pairs: Vec<Pair> = (0..40)
            .map(|i| {
                let ray = Vector3::new((i % 8) as f64 * 0.2 - 0.7, (i / 8) as f64 * 0.3 - 0.6, 1.0);
                let there = truth.r * ray * (2.0 + (i % 5) as f64) + truth.t;
                let mut jittered =
                    |p: Vector3<f64>| Vector2::new(p.x / p.z + jitter(), p.y / p.z + jitter());
                (jittered(ray), jittered(there))
            })
            .collect();
        let best = truth.refine(&pairs, f64::INFINITY);
        let cost = |step: Vector3<f64>, slide: Vector3<f64>| {
            let moved = Motion {
                r: Rotation3::new(step).into_inner() * best.r,
                t: (best.t + slide).normalize(),
            };
            epipolar_cost(&moved.essential(), &pairs, f64::INFINITY, f64::INFINITY)
        };
        let least = cost(Vector3::zeros(), Vector3::zeros());
        for axis in [Vector3::x(), Vector3::y(), Vector3::z()] {
            for size in [-2e-6, 2e-6] {
                assert!(cost(axis * size, Vector3::zeros()) > least);
                assert!(cost(Vector3::zeros(), axis * size) > least);
            }
        }
    }
}
