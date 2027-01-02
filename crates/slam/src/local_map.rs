//! Map maintenance shared by both tracking modes: matching map points to a
//! frame by projection, pose refinement on those matches, the keyframe policy,
//! monocular map extension by triangulation between keyframes, and fusion and
//! culling of the points that produces.

use crate::mapping::MapExt;
use crate::types::{FeatureDepth, KeyFrame, MapPoint, WorldMap};
use cv_core::{CameraIntrinsics, KeyPoint, Pose, TypedPose, hamming_distance};
use cv_features::Descriptors;
use nalgebra::{
    Matrix2, Matrix2x3, Matrix3, Matrix6, Point2, Point3, UnitQuaternion, Vector2, Vector3, Vector6,
};
use rayon::prelude::*;
use std::sync::{Arc, RwLock};

/// Largest Hamming distance (of 256 bits) accepted for a projection match.
pub(crate) const MAX_PROJECTION_HAMMING: u32 = 64;
/// Largest Hamming distance accepted when matching two keyframes for
/// triangulation. Tighter than for tracking: a wrong pair here becomes a wrong
/// map point that every later frame is pulled towards.
const MAX_TRIANGULATION_HAMMING: u32 = 50;
/// Ratio for keyframe-to-keyframe matching along the epipolar line.
const TRIANGULATION_RATIO: f64 = 0.8;
/// Epipolar distance (pixels) for a keyframe-to-keyframe candidate.
const EPIPOLAR_PX: f64 = 2.0;
/// Reprojection error a new map point may have in the keyframes that show it, in
/// standard deviations (see [`feature_sigma`]).
const TRIANGULATION_REPROJ_SIGMAS: f64 = 2.0;
/// Smallest angle between the two viewing rays of a new map point that are furthest
/// apart, in standard deviations of that angle. Below it the depth is unknown.
const MIN_PARALLAX_SIGMAS: f64 = 2.0;
/// The same for a thing at the median depth of the scene in that direction. The noise
/// makes the measured angle of a point larger or smaller, and where most angles are
/// near [`MIN_PARALLAX_SIGMAS`], those that pass are the ones it made larger. Such
/// points are too close, all of them, and the scale of the map follows. This angle does
/// not depend on the noise of the point.
const MIN_USUAL_PARALLAX_SIGMAS: f64 = 6.0;
/// Projection window in which a map point and a keyframe feature are the same
/// corner. Wider than the triangulation check: fusion runs after the pose is
/// known, and a duplicate's own error is what it is absorbing.
const FUSE_PX: f64 = 3.0;
/// Largest Hamming distance at which fusion treats two descriptors as the same
/// corner. The triangulation gate, which is the same decision made earlier.
const FUSE_HAMMING: u32 = 50;
/// Keyframes a point is given, after the one it was born in, to be seen again.
/// A point that still has only its creating observations by then is removed.
const CULL_MIN_AGE: u64 = 2;

/// Largest Hamming distance and ratio to the second best for a match without
/// a pose to guide it.
const MATCH_HAMMING: u32 = 64;
const MATCH_RATIO: f64 = 0.8;

/// Mutual nearest neighbours under a ratio test: `(point, query index)`.
pub(crate) fn match_descriptors(query: &[&[u8]], points: &[(usize, &[u8])]) -> Vec<(usize, usize)> {
    let mut back = vec![(u32::MAX, usize::MAX); points.len()];
    let mut forward = Vec::with_capacity(query.len());
    for (qi, q) in query.iter().enumerate() {
        let (mut best, mut second, mut at) = (u32::MAX, u32::MAX, usize::MAX);
        for (pi, (_, d)) in points.iter().enumerate() {
            let h = hamming_distance(q, d);
            if h < best {
                (second, best, at) = (best, h, pi);
            } else if h < second {
                second = h;
            }
            if h < back[pi].0 {
                back[pi] = (h, qi);
            }
        }
        if best <= MATCH_HAMMING && f64::from(best) < MATCH_RATIO * f64::from(second) {
            forward.push((at, qi));
        }
    }
    forward
        .into_iter()
        .filter(|&(at, qi)| back[at].1 == qi)
        .map(|(at, qi)| (points[at].0, qi))
        .collect()
}

/// Pixel projection of a world point, or `None` behind the camera.
pub(crate) fn project(k: &CameraIntrinsics, pose: &Pose, p: &Vector3<f64>) -> Option<Point2<f64>> {
    let c = pose.rotation * p + pose.translation;
    if c.z <= 1e-9 {
        return None;
    }
    Some(Point2::new(
        k.fx * c.x / c.z + k.cx,
        k.fy * c.y / c.z + k.cy,
    ))
}

fn reprojection_px(k: &CameraIntrinsics, pose: &Pose, p: &Vector3<f64>, obs: &Point2<f64>) -> f64 {
    project(k, pose, p).map_or(f64::INFINITY, |q| (q - obs).norm())
}

/// World -> camera pose of a keyframe (whose pose is stored camera -> world).
pub(crate) fn keyframe_world_to_camera(p: &TypedPose) -> Pose {
    let r_wc = p.rotation.cast::<f64>();
    let c = p.position.cast::<f64>().coords;
    let r_cw = r_wc.transpose();
    Pose::new(r_cw, -(r_cw * c))
}

/// Tracked points a keyframe must observe to belong to the local map. One or
/// two can be wrong matches, and would connect it to an unrelated place.
const MIN_LOCAL_VOTES: usize = 3;

/// Indices, in order, of the points observed by the keyframes that observe
/// `tracked`: the part of the map around the camera.
pub(crate) fn local_points(map: &WorldMap, tracked: &[Arc<RwLock<MapPoint>>]) -> Vec<usize> {
    let mut votes = vec![0usize; map.keyframes.len()];
    for p in tracked {
        for &(kf, _) in &p.read().unwrap_or_else(|e| e.into_inner()).observations {
            if let Some(v) = votes.get_mut(kf as usize) {
                *v += 1;
            }
        }
    }
    let mut local = vec![false; map.points.len()];
    for (kf, votes) in map.keyframes.iter().zip(votes) {
        if votes < MIN_LOCAL_VOTES {
            continue;
        }
        let kf = kf.read().unwrap_or_else(|e| e.into_inner());
        for &id in kf.map_points.iter().flatten() {
            if let Some(slot) = local.get_mut(id as usize) {
                *slot = true;
            }
        }
    }
    (0..local.len()).filter(|&i| local[i]).collect()
}

/// Match map points to a frame's descriptors by projecting them with `pose`
/// and searching a `radius`-pixel window around each projection.
///
/// This is how a tracked frame finds the map: the motion prediction (or a
/// coarse pose) says where each point should be, so a point only competes
/// with the handful of features near its projection. Matching against the
/// whole map with a global ratio test instead rejects every point that has a
/// near-duplicate anywhere in the map - and a map that grows by keyframes has
/// many, since neighbouring keyframes see the same surfaces.
///
/// `points` limits the search to those map indices; `None` is the whole map.
///
/// Returns `(map index, descriptor index)`; each descriptor is used at most
/// once (the closest map point keeps it).
pub(crate) fn match_by_projection(
    k: &CameraIntrinsics,
    descriptors: &Descriptors,
    map: &WorldMap,
    points: Option<&[usize]>,
    pose: &Pose,
    radius: f64,
) -> Vec<(usize, usize)> {
    let r2 = radius * radius;
    let kps: Vec<Point2<f64>> = descriptors
        .descriptors
        .iter()
        .map(|d| Point2::new(d.keypoint.x, d.keypoint.y))
        .collect();
    // An equal Hamming distance keeps the lower keypoint index, which is what a forward
    // scan kept.
    let grid = FeatureGrid::new(&kps, radius);
    let mut best_for_query: Vec<Option<(u32, usize)>> = vec![None; kps.len()];
    for i in 0..points.map_or(map.points.len(), <[usize]>::len) {
        let mi = points.map_or(i, |ids| ids[i]);
        let p = read_point(map, mi);
        let Some(uv) = project(k, pose, &p.world_pos.coords.cast::<f64>()) else {
            continue;
        };
        // No ratio test inside the window: ORB detects the same corner at
        // several pyramid levels, so the runner-up is usually the same corner
        // and a ratio of 0.9 rejected ~30% of correct matches (measured on
        // the RGB-D scene: 102 -> 146 matches for 401 points). The window and
        // the pose refinement's reprojection test do that job instead.
        let mut best = (u32::MAX, usize::MAX);
        if let Some(grid) = &grid {
            for &qi in grid.rows_near(&uv).flatten() {
                consider_projection_candidate(
                    qi,
                    uv,
                    r2,
                    &kps,
                    &p.descriptor,
                    &descriptors.descriptors[qi].data,
                    &mut best,
                );
            }
        } else {
            for qi in 0..kps.len() {
                consider_projection_candidate(
                    qi,
                    uv,
                    r2,
                    &kps,
                    &p.descriptor,
                    &descriptors.descriptors[qi].data,
                    &mut best,
                );
            }
        }
        if best.0 > MAX_PROJECTION_HAMMING {
            continue;
        }
        let slot = &mut best_for_query[best.1];
        if slot.is_none_or(|(d, _)| best.0 < d) {
            *slot = Some((best.0, mi));
        }
    }
    best_for_query
        .iter()
        .enumerate()
        .filter_map(|(qi, s)| s.map(|(_, mi)| (mi, qi)))
        .collect()
}

/// Features by where they are in the image, in square cells of the search radius.
struct FeatureGrid {
    radius: f64,
    corner: Point2<f64>,
    columns: usize,
    rows: usize,
    /// Where each cell begins in `features`, row by row, and where the last one ends.
    starts: Vec<usize>,
    features: Vec<usize>,
}

/// More cells than this are not worth it: the radius is tiny or a feature far away.
const MAX_GRID_CELLS: f64 = 1e5;

impl FeatureGrid {
    /// `None` if there is nothing to gain from a grid.
    fn new(features: &[Point2<f64>], radius: f64) -> Option<Self> {
        let finite = |f: &Point2<f64>| f.x.is_finite() && f.y.is_finite();
        if !(radius.is_finite() && radius > 0.0) || !features.iter().all(finite) {
            return None;
        }
        let first = *features.first()?;
        let (low, high) = features
            .iter()
            .fold((first, first), |(low, high), f| (low.inf(f), high.sup(f)));
        let size = (high - low) / radius;
        if (size.x + 1.0) * (size.y + 1.0) > MAX_GRID_CELLS {
            return None;
        }
        let (columns, rows) = (size.x as usize + 1, size.y as usize + 1);
        let cell = |f: &Point2<f64>| {
            let at = (f - low) / radius;
            (at.y as usize).min(rows - 1) * columns + (at.x as usize).min(columns - 1)
        };
        let mut starts = vec![0; columns * rows + 1];
        for f in features {
            starts[cell(f) + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut next = starts.clone();
        let mut sorted = vec![0; features.len()];
        for (i, f) in features.iter().enumerate() {
            let at = &mut next[cell(f)];
            sorted[*at] = i;
            *at += 1;
        }
        Some(Self {
            radius,
            corner: low,
            columns,
            rows,
            starts,
            features: sorted,
        })
    }

    /// All features within the radius of `at`, and some more.
    fn rows_near(&self, at: &Point2<f64>) -> impl Iterator<Item = &[usize]> {
        let at = (at - self.corner) / self.radius;
        // A little wider than the radius, for what is lost in rounding.
        let cells = |at: f64, n: usize| {
            let (low, high) = ((at - 1.000_001).max(0.0), at + 1.000_001);
            let end = if high < 0.0 {
                0
            } else {
                (high as usize).saturating_add(1).min(n)
            };
            (low as usize).min(end)..end
        };
        let (columns, rows) = (cells(at.x, self.columns), cells(at.y, self.rows));
        rows.map(move |row| {
            let row = row * self.columns;
            &self.features[self.starts[row + columns.start]..self.starts[row + columns.end]]
        })
    }
}

/// Radius gate, then Hamming. Equal distances keep the lower keypoint index.
fn consider_projection_candidate(
    qi: usize,
    uv: Point2<f64>,
    r2: f64,
    kps: &[Point2<f64>],
    map_desc: &[u8],
    query_desc: &[u8],
    best: &mut (u32, usize),
) {
    if (kps[qi] - uv).norm_squared() > r2 {
        return;
    }
    let d = hamming_distance(map_desc, query_desc);
    if d < best.0 || (d == best.0 && qi < best.1) {
        *best = (d, qi);
    }
}

/// Standard deviation of a feature's position in pixels: one pixel of the
/// pyramid level it was found on. ORB gives the size of its patch there.
pub(crate) fn feature_sigma(kp: &KeyPoint) -> f64 {
    (kp.size / 31.0).max(1.0)
}

/// Where a frame sees a map point.
pub(crate) struct Sighting {
    pub point: Vector3<f64>,
    pub uv: Point2<f64>,
    /// See [`feature_sigma`].
    pub sigma: f64,
    pub depth: Option<FeatureDepth>,
    /// Covariance of `point`; zero if it counts as known.
    pub spread: Matrix3<f64>,
}

impl Sighting {
    /// Turns a reprojection error seen from `pose`, in units of `sigma`, into one with
    /// unit covariance, where that of the feature and that of the point count together.
    fn whitening(&self, k: &CameraIntrinsics, pose: &Pose) -> Matrix2<f64> {
        let c = pose.rotation * self.point + pose.translation;
        if c.z <= 1e-9 || self.spread == Matrix3::zeros() {
            return Matrix2::identity();
        }
        let j = projection_jacobian(k, &c) / self.sigma * pose.rotation_matrix();
        let covariance = Matrix2::identity() + j * self.spread * j.transpose();
        let information = covariance.try_inverse().and_then(|i| i.cholesky());
        information.map_or_else(Matrix2::identity, |c| c.l().transpose())
    }
}

/// How the projection of a point moves with the point, in camera coordinates.
fn projection_jacobian(k: &CameraIntrinsics, c: &Vector3<f64>) -> Matrix2x3<f64> {
    let (fx, fy) = (k.fx / c.z, k.fy / c.z);
    Matrix2x3::new(fx, 0.0, -fx * c.x / c.z, 0.0, fy, -fy * c.y / c.z)
}

/// Residuals in standard deviations, with their Huber thresholds: the 95 %
/// bounds of the chi-square distribution for two and for one dimension.
const HUBER_PIXEL: f64 = 2.447;
const HUBER_DEPTH: f64 = 1.96;
/// The same for [`Expected`]. Of the frames of TUM fr1/room, 0.4 % are that far off, and 3 %
/// of those of fr1/desk, by the ground truth interpolated to the times of the images.
const HUBER_MOTION: f64 = 3.0;

/// Where a camera should be that goes on as before.
#[derive(Clone, Copy)]
pub(crate) struct Expected {
    pose: Pose,
    /// Turns the difference between two poses, the turn first and then the way, into one
    /// with unit covariance.
    whiten: Matrix6<f64>,
}

impl Expected {
    pub fn new(pose: Pose, whiten: Matrix6<f64>) -> Self {
        Self { pose, whiten }
    }

    pub fn pose(&self) -> &Pose {
        &self.pose
    }

    /// With the standard deviations of the direction about each axis, in radians, and of the
    /// position along each.
    pub fn with_sigmas(pose: Pose, turn: f64, place: f64) -> Self {
        let weight = |i: usize| 1.0 / if i < 3 { turn } else { place };
        let whiten = Matrix6::from_diagonal(&Vector6::from_fn(|i, _| weight(i)));
        Self { pose, whiten }
    }

    /// How far away `pose` is in standard deviations, turn and way, with the gradient for
    /// the update of [`refine_pose`] near this pose.
    fn residual(&self, pose: &Pose) -> (Vector6<f64>, Matrix6<f64>) {
        let turn = pose.rotation * self.pose.rotation.inverse();
        let from = turn * self.pose.translation;
        let (w, v) = (turn.scaled_axis(), pose.translation - from);
        let mut j = Matrix6::identity();
        j.fixed_view_mut::<3, 3>(3, 0).copy_from(&skew(&from));
        let r = Vector6::new(w.x, w.y, w.z, v.x, v.y, v.z);
        (self.whiten * r, self.whiten * j)
    }

    /// People stop and bump into things, so a large surprise counts less than it would
    /// under a normal distribution.
    fn cost(&self, pose: &Pose) -> f64 {
        huber(self.residual(pose).0.norm(), HUBER_MOTION)
    }
}

fn huber(r: f64, at: f64) -> f64 {
    if r <= at { r * r } else { at * (2.0 * r - at) }
}

/// What came out of [`refine_pose`].
pub(crate) struct Refined {
    pub pose: Pose,
    /// Which sightings have a pixel error within the threshold.
    pub inliers: Vec<bool>,
    /// How much the sightings speak for the pose. Each inlier counts up to the square of the
    /// threshold, less its squared errors in standard deviations, and what the pose is away
    /// from the expected one is taken off. An error in depth costs at most that square, so an
    /// inlier that is much too near or too far speaks against the pose.
    pub score: f64,
    /// How well the inliers alone fix the pose, without what was expected: the inverse of its
    /// covariance, for a difference as [`Expected`] has it.
    pub information: Matrix6<f64>,
}

/// The pose that agrees best with `sightings`, and with what is `expected`: Gauss-Newton
/// with a robust cost, from `initial`. Inliers are the sightings whose pixel error is
/// within `threshold` standard deviations.
pub(crate) fn refine_pose(
    k: &CameraIntrinsics,
    initial: &Pose,
    expected: Option<&Expected>,
    sightings: &[Sighting],
    threshold: f64,
) -> Refined {
    refine_pose_with_rays(k, initial, expected, sightings, &[], threshold)
}

/// [`refine_pose`] that also uses features without a map point.
pub(crate) fn refine_pose_with_rays(
    k: &CameraIntrinsics,
    initial: &Pose,
    expected: Option<&Expected>,
    sightings: &[Sighting],
    rays: &[Ray],
    threshold: f64,
) -> Refined {
    let whiten: Vec<Matrix2<f64>> = sightings.iter().map(|s| s.whitening(k, initial)).collect();
    let error = |pose: &Pose, s: &Sighting, whiten: &Matrix2<f64>| {
        project(k, pose, &s.point).map_or(f64::INFINITY, |q| (whiten * (q - s.uv)).norm() / s.sigma)
    };
    let agree = |pose: &Pose| -> Vec<bool> {
        sightings
            .iter()
            .zip(&whiten)
            .map(|(s, w)| error(pose, s, w) < threshold)
            .collect()
    };
    let rays_agree = |pose: &Pose, round: usize| -> Vec<bool> {
        let within = RAY_GATES[round.min(RAY_GATES.len() - 1)];
        rays.iter().map(|r| r.error(k, pose) < within).collect()
    };
    let depth_error = |c: &Vector3<f64>, d: &FeatureDepth| {
        let scale = f64::from(d.weight) * k.fx / f64::from(d.z);
        ((c.z - f64::from(d.z)) * scale, scale)
    };
    let surprise = |pose: &Pose| expected.map_or(0.0, |e| e.cost(pose));
    // A wrong match far off must not pull at all, so only what agrees counts,
    // with some room for the pose to improve.
    let cost = |pose: &Pose, used: &[bool], used_rays: &[bool]| -> f64 {
        let of = |s: &Sighting, w: &Matrix2<f64>| {
            let c = pose.rotation * s.point + pose.translation;
            let depth = s
                .depth
                .map_or(0.0, |d| huber(depth_error(&c, &d).0.abs(), HUBER_DEPTH));
            huber(error(pose, s, w).min(1e6), HUBER_PIXEL) + depth
        };
        let points: f64 = sightings
            .iter()
            .zip(&whiten)
            .zip(used)
            .filter(|(_, u)| **u)
            .map(|((s, w), _)| of(s, w))
            .sum();
        let rays: f64 = rays
            .iter()
            .zip(used_rays)
            .filter(|(_, u)| **u)
            .map(|(r, _)| r.weight * huber(r.error(k, pose).min(1e6), HUBER_PIXEL))
            .sum();
        points + rays + surprise(pose)
    };
    // What the image says at `pose`: the normal equations of a step of it.
    let normal = |pose: &Pose, inliers: &[bool], ray_inliers: &[bool]| {
        let mut h = Matrix6::<f64>::zeros();
        let mut g = Vector6::<f64>::zeros();
        let used = sightings.iter().zip(&whiten).zip(inliers);
        for ((s, whiten), _) in used.filter(|(_, ok)| **ok) {
            let turned = pose.rotation * s.point;
            let c = turned + pose.translation;
            if c.z <= 1e-9 {
                continue;
            }
            // R <- exp(w) R, t <- t + v moves c by w x turned + v.
            let mut add = |row: Vector3<f64>, r: f64, w: f64| {
                let m = turned.cross(&row);
                let j = Vector6::new(m.x, m.y, m.z, row.x, row.y, row.z);
                h += w * j * j.transpose();
                g += w * r * j;
            };
            let (fx, fy) = (k.fx / s.sigma, k.fy / s.sigma);
            let rx = fx * c.x / c.z + (k.cx - s.uv.x) / s.sigma;
            let ry = fy * c.y / c.z + (k.cy - s.uv.y) / s.sigma;
            let ju = Vector3::new(fx, 0.0, -fx * c.x / c.z) / c.z;
            let jv = Vector3::new(0.0, fy, -fy * c.y / c.z) / c.z;
            let r = whiten * Vector2::new(rx, ry);
            let w = (HUBER_PIXEL / r.x.hypot(r.y)).min(1.0);
            add(ju * whiten.m11 + jv * whiten.m12, r.x, w);
            add(ju * whiten.m21 + jv * whiten.m22, r.y, w);
            if let Some(d) = &s.depth {
                let (r, scale) = depth_error(&c, d);
                add(
                    Vector3::new(0.0, 0.0, scale),
                    r,
                    (HUBER_DEPTH / r.abs()).min(1.0),
                );
            }
        }
        for (ray, _) in rays.iter().zip(ray_inliers).filter(|(_, ok)| **ok) {
            let Some(parts) = ray.residuals(k, pose) else {
                continue;
            };
            let w = ray.weight * (HUBER_PIXEL / parts[0].0.hypot(parts[1].0)).min(1.0);
            for (r, j) in parts {
                h += w * j * j.transpose();
                g += w * r * j;
            }
        }
        (h, g)
    };
    let mut pose = *initial;
    let mut inliers = agree(&pose);
    let mut ray_inliers = rays_agree(&pose, 0);
    for round in 0..4 {
        if inliers.iter().filter(|ok| **ok).count() < 6 {
            break;
        }
        let mut lambda = 1e-4;
        let mut now = cost(&pose, &inliers, &ray_inliers);
        for _ in 0..10 {
            let (mut h, mut g) = normal(&pose, &inliers, &ray_inliers);
            if let Some(expected) = expected {
                let (r, j) = expected.residual(&pose);
                let w = (HUBER_MOTION / r.norm()).min(1.0);
                h += w * j.transpose() * j;
                g += w * j.transpose() * r;
            }
            for i in 0..6 {
                h[(i, i)] *= 1.0 + lambda;
            }
            let Some(step) = h.cholesky().map(|c| c.solve(&-g)) else {
                break;
            };
            let turn = UnitQuaternion::from_scaled_axis(step.fixed_rows::<3>(0).into_owned());
            let next = Pose::from_quat_translation(
                turn * pose.rotation,
                pose.translation + step.fixed_rows::<3>(3),
            );
            let then = cost(&next, &inliers, &ray_inliers);
            if then < now {
                let done = now - then < 1e-6 * now;
                (pose, now, lambda) = (next, then, lambda * 0.1);
                if done {
                    break;
                }
            } else {
                lambda *= 100.0;
                if lambda > 1e4 {
                    break;
                }
            }
        }
        let next = (agree(&pose), rays_agree(&pose, round + 1));
        if next.0 == inliers && next.1 == ray_inliers {
            break;
        }
        (inliers, ray_inliers) = next;
    }
    let most = threshold * threshold;
    let gain = |s: &Sighting, w: &Matrix2<f64>| {
        let c = pose.rotation * s.point + pose.translation;
        let depth = s.depth.map_or(0.0, |d| depth_error(&c, &d).0.powi(2));
        most - error(&pose, s, w).powi(2) - depth.min(most)
    };
    let gains: f64 = sightings
        .iter()
        .zip(&whiten)
        .zip(&inliers)
        .filter(|(_, ok)| **ok)
        .map(|((s, w), _)| gain(s, w))
        .sum();
    // A step turns the camera and then moves it, the difference between two poses also moves
    // it by the turn.
    let mut of_step = Matrix6::identity();
    of_step
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&-skew(&pose.translation));
    let (h, _) = normal(&pose, &inliers, &ray_inliers);
    Refined {
        score: gains - surprise(&pose),
        information: of_step.transpose() * h * of_step,
        pose,
        inliers,
    }
}

/// Largest [`Ray::error`] that counts, by round: far at first, because the pose may be
/// some way off.
const RAY_GATES: [f64; 3] = [10.0, 5.0, 2.0];
/// The keyframes that [`unmapped_rays`] uses, counted back from the newest one.
const RAY_KEYFRAMES: [usize; 5] = [1, 2, 4, 8, 16];
/// The search window for a feature in one of them, in pixels: this much, and twice what
/// the way between the cameras moves a thing at the median depth...
const RAY_SEARCH_PX: f64 = 20.0;
/// ...but at most this much.
const RAY_SEARCH_MAX_PX: f64 = 100.0;
/// The smallest depth that such a feature may have, over the median depth.
const RAY_NEAREST: f64 = 0.2;

/// A feature of a frame that a keyframe shows too, where no map point says how far
/// away it is. It still holds the direction of the camera, which a few map points in a
/// corner of the image do not.
pub(crate) struct Ray {
    /// The keyframe, and the feature in it as a normalised homogeneous point.
    from: Pose,
    old: Vector3<f64>,
    /// The feature in the frame, likewise.
    new: Vector3<f64>,
    /// Standard deviation in pixels of the two together.
    sigma: f64,
    /// The smallest depth in the keyframe that is considered.
    nearest: f64,
    /// One over the number of keyframes that show the feature.
    weight: f64,
}

impl Ray {
    /// How far the feature is from where the frame, at `pose`, can see the thing that
    /// the keyframe shows, whose distance is free between [`Ray::nearest`] and
    /// infinity. Up to two residuals in standard deviations with their gradients
    /// for the update of [`refine_pose`]: across the epipolar line, and beyond an end
    /// of the visible part of it. The second one is what tells a camera that turns
    /// from one that moves.
    fn residuals(&self, k: &CameraIntrinsics, pose: &Pose) -> Option<[(f64, Vector6<f64>); 2]> {
        let across = pose.rotation * self.from.rotation.inverse();
        // Along the ray, over its depth in the keyframe: `far + t / depth`.
        let far = across * self.old;
        let centre = -(across * self.from.translation);
        let t = pose.translation + centre;
        let near = far + t / self.nearest;
        if far.z <= 0.05 || near.z <= 0.05 {
            return None;
        }
        let px = |c: &Vector3<f64>| Vector2::new(k.fx * c.x / c.z, k.fy * c.y / c.z);
        let uv = Vector2::new(k.fx * self.new.x, k.fy * self.new.y);
        let (from, to) = (px(&far), px(&near));
        let length = (to - from).norm();
        // On a segment of less than a hundredth of a pixel every place is the same.
        let along = if length > 0.01 {
            (to - from) / length
        } else {
            Vector2::x()
        };
        let place = (uv - from).dot(&along).clamp(0.0, length);
        // Inverse depth of that place: `from + place * along` is `px(far + rho * t)`.
        let share = if length > 0.01 { place / length } else { 0.0 };
        let rho = share * far.z / (far.z * share + near.z * (1.0 - share)) / self.nearest;
        let c = far + rho * t;
        let r = px(&c) - uv;
        let jacobian = projection_jacobian(k, &c);
        let gradient = |n: Vector2<f64>| {
            let row = jacobian.transpose() * n;
            let w = far.cross(&row) + rho * centre.cross(&row);
            let v = rho * row;
            Vector6::new(w.x, w.y, w.z, v.x, v.y, v.z) / self.sigma
        };
        let side = Vector2::new(-along.y, along.x);
        let at_end = place <= 0.0 || place >= length;
        let end = if at_end {
            (r.dot(&along) / self.sigma, gradient(along))
        } else {
            (0.0, Vector6::zeros())
        };
        Some([(r.dot(&side) / self.sigma, gradient(side)), end])
    }

    fn error(&self, k: &CameraIntrinsics, pose: &Pose) -> f64 {
        self.residuals(k, pose)
            .map_or(f64::INFINITY, |[a, b]| a.0.hypot(b.0))
    }
}

/// Pairs of features of a frame (those that are not `mapped`) and of the last
/// keyframes that no map point accounts for. They are found by descriptor in a wide
/// window around where a turn alone would move them, so that they do not depend on
/// the position in `pose`.
pub(crate) fn unmapped_rays(
    k: &CameraIntrinsics,
    map: &WorldMap,
    frame: &Descriptors,
    mapped: &[bool],
    pose: &Pose,
    part: usize,
) -> Vec<Ray> {
    let norm = |kp: &KeyPoint| Vector3::new((kp.x - k.cx) / k.fx, (kp.y - k.cy) / k.fy, 1.0);
    let same_part = map.keyframes_of(part);
    let in_keyframe = |&back: &usize| -> Vec<(usize, Ray)> {
        let Some(&kf) = same_part
            .len()
            .checked_sub(back)
            .and_then(|i| same_part.get(i))
        else {
            return Vec::new();
        };
        let Some(median) = keyframe_median_depth(map, kf) else {
            return Vec::new();
        };
        let kf = map.keyframes[kf].read().unwrap_or_else(|e| e.into_inner());
        let from = keyframe_world_to_camera(&kf.pose);
        let baseline = (pose.inverse().translation - from.inverse().translation).norm();
        let radius = (RAY_SEARCH_PX + 2.0 * k.fx * baseline / median).min(RAY_SEARCH_MAX_PX);
        let turn = pose.rotation * from.rotation.inverse();
        let old: Vec<(usize, Point2<f64>)> = (0..kf.map_points.len())
            .filter(|&i| kf.map_points[i].is_none())
            .filter_map(|i| {
                let c = turn * norm(&kf.descriptors.descriptors[i].keypoint);
                let at = Point2::new(k.fx * c.x / c.z + k.cx, k.fy * c.y / c.z + k.cy);
                (c.z > 0.1).then_some((i, at))
            })
            .collect();
        let mut best_for_old = vec![(u32::MAX, usize::MAX); old.len()];
        let mut found = Vec::new();
        for (qi, q) in frame
            .descriptors
            .iter()
            .enumerate()
            .filter(|(i, _)| !mapped[*i])
        {
            let (mut best, mut second, mut at) = (u32::MAX, u32::MAX, usize::MAX);
            for (oi, (ti, uv)) in old.iter().enumerate() {
                let (dx, dy) = (uv.x - q.keypoint.x, uv.y - q.keypoint.y);
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let h = hamming_distance(&q.data, &kf.descriptors.descriptors[*ti].data);
                if h < best {
                    (second, best, at) = (best, h, oi);
                } else if h < second {
                    second = h;
                }
                if h < best_for_old[oi].0 {
                    best_for_old[oi] = (h, qi);
                }
            }
            if best <= MAX_TRIANGULATION_HAMMING
                && f64::from(best) < TRIANGULATION_RATIO * f64::from(second)
            {
                found.push((qi, at));
            }
        }
        found
            .into_iter()
            .filter(|&(qi, oi)| best_for_old[oi].1 == qi)
            .map(|(qi, oi)| {
                let (new, old) = (
                    &frame.descriptors[qi].keypoint,
                    &kf.descriptors.descriptors[old[oi].0].keypoint,
                );
                let ray = Ray {
                    from,
                    old: norm(old),
                    new: norm(new),
                    sigma: feature_sigma(new).hypot(feature_sigma(old)),
                    nearest: RAY_NEAREST * median,
                    weight: 1.0,
                };
                (qi, ray)
            })
            .collect()
    };
    // Each ray with the feature of the frame it goes through.
    let found: Vec<Vec<(usize, Ray)>> = RAY_KEYFRAMES.par_iter().map(in_keyframe).collect();
    let mut keyframes = vec![0usize; frame.len()];
    for (feature, _) in found.iter().flatten() {
        keyframes[*feature] += 1;
    }
    found
        .into_iter()
        .flatten()
        .map(|(feature, ray)| Ray {
            weight: 1.0 / keyframes[feature] as f64,
            ..ray
        })
        .collect()
}

/// The sightings behind `(map index, descriptor index)` pairs, in order. `depths` count
/// only if the points, which are in one part of the map, have their place in metres.
pub(crate) fn sightings(
    map: &WorldMap,
    descriptors: &Descriptors,
    depths: &[Option<FeatureDepth>],
    pairs: &[(usize, usize)],
) -> Vec<Sighting> {
    let metric = |&(point, _): &(usize, usize)| map.is_metric(map.part_of_point(point));
    let depths = if !depths.is_empty() && pairs.first().is_some_and(metric) {
        depths
    } else {
        &[]
    };
    pairs
        .iter()
        .map(|&(point, feature)| {
            let kp = &descriptors.descriptors[feature].keypoint;
            Sighting {
                point: read_point(map, point).world_pos.coords.cast(),
                uv: Point2::new(kp.x, kp.y),
                sigma: feature_sigma(kp),
                depth: depths.get(feature).copied().flatten(),
                spread: Matrix3::zeros(),
            }
        })
        .collect()
}

/// How well the features that show a point determine its position, as a covariance.
/// The keyframes count as exact. A point with a measured depth counts as known.
pub(crate) fn point_spread(k: &CameraIntrinsics, map: &WorldMap, point: usize) -> Matrix3<f64> {
    let p = read_point(map, point);
    if p.depth_m.is_some() {
        return Matrix3::zeros();
    }
    let x = p.world_pos.coords.cast::<f64>();
    let mut h = Matrix3::<f64>::zeros();
    for &(kf, feature) in &p.observations {
        let Some(kf) = map.keyframes.get(kf as usize) else {
            continue;
        };
        let kf = kf.read().unwrap_or_else(|e| e.into_inner());
        let sigma = feature_sigma(&kf.descriptors.descriptors[feature].keypoint);
        let r = kf.pose.rotation.cast::<f64>().transpose();
        let c = r * (x - kf.pose.position.coords.cast::<f64>());
        if c.z <= 1e-9 {
            continue;
        }
        let j = projection_jacobian(k, &c) / sigma * r;
        // Without parallax the distance is only known to be of this order.
        h += j.transpose() * j + Matrix3::identity() / c.norm_squared();
    }
    h.try_inverse().unwrap_or_else(Matrix3::zeros)
}

/// Median depth of the map points a keyframe observes, in its own camera.
pub(crate) fn keyframe_median_depth(map: &WorldMap, kf_index: usize) -> Option<f64> {
    let kf = map.keyframes[kf_index]
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let w2c = keyframe_world_to_camera(&kf.pose);
    let mut depths: Vec<f64> = kf
        .map_points
        .iter()
        .flatten()
        .filter_map(|&id| map.points.get(id as usize))
        .map(|p| {
            let p = p.read().unwrap_or_else(|e| e.into_inner());
            (w2c.rotation * p.world_pos.coords.cast::<f64>() + w2c.translation).z
        })
        .filter(|z| *z > 0.0)
        .collect();
    if depths.is_empty() {
        return None;
    }
    depths.sort_by(|a, b| a.total_cmp(b));
    Some(depths[depths.len() / 2])
}

/// The `most` keyframes that see the largest number of `points`, best first.
pub(crate) fn keyframes_that_see(map: &WorldMap, points: &[usize], most: usize) -> Vec<usize> {
    let mut votes = vec![0usize; map.keyframes.len()];
    for &i in points {
        for &(kf, _) in &read_point(map, i).observations {
            if let Some(v) = votes.get_mut(kf as usize) {
                *v += 1;
            }
        }
    }
    let mut seeing: Vec<usize> = (0..votes.len())
        .filter(|&i| votes[i] >= MIN_LOCAL_VOTES)
        .collect();
    seeing.sort_by_key(|&i| std::cmp::Reverse((votes[i], i)));
    seeing.truncate(most);
    seeing
}

/// How far a tracked frame has moved from a keyframe, and how much of that
/// keyframe's map there is to track.
pub(crate) struct KeyframeDistance {
    /// Established map points the keyframe observes: those seen by at
    /// least one other keyframe too (ORB-SLAM's reference count). A point a
    /// keyframe has just back-projected from depth has not yet been matched
    /// in any other view, and many never will be (weak corners, the same
    /// corner at several pyramid levels), so counting them makes a well
    /// tracked frame look like it lost most of the map. If the keyframe has
    /// none (the first one), every point it observes counts.
    pub reference: usize,
    /// Camera-centre distance to the keyframe over its median scene
    /// depth: scale-free, so the same policy works for monocular maps.
    pub baseline_ratio: f64,
    /// Rotation from the keyframe, degrees.
    pub rotation_deg: f64,
}

/// `None` if the keyframe has no map points.
pub(crate) fn distance_to_keyframe(
    map: &WorldMap,
    keyframe: usize,
    pose: &Pose,
) -> Option<KeyframeDistance> {
    let median = keyframe_median_depth(map, keyframe)?;
    let kf = map.keyframes[keyframe]
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let ids: Vec<u64> = kf.map_points.iter().flatten().copied().collect();
    let established = ids
        .iter()
        .filter_map(|&id| map.points.get(id as usize))
        .filter(|p| {
            p.read()
                .unwrap_or_else(|e| e.into_inner())
                .observations
                .len()
                >= 2
        })
        .count();
    let reference = if established > 0 {
        established
    } else {
        ids.len()
    };
    let kf_c2w_r = kf.pose.rotation.cast::<f64>();
    let kf_c = kf.pose.position.cast::<f64>().coords;
    let c2w = pose.inverse();
    let rel = UnitQuaternion::from_matrix(&(kf_c2w_r.transpose() * c2w.rotation_matrix()));
    Some(KeyframeDistance {
        reference,
        baseline_ratio: (c2w.translation - kf_c).norm() / median,
        rotation_deg: rel.angle().to_degrees(),
    })
}

/// Sampson distance of `x2ᵀ E x1 = 0` for normalised homogeneous points.
/// The matcher uses [`sampson_precomputed`]; this form is the reference the
/// gate is checked against.
#[cfg(test)]
fn sampson(e: &Matrix3<f64>, a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    let ea = e * a;
    let etb = e.transpose() * b;
    let num = b.dot(&ea).powi(2);
    let den = ea.x * ea.x + ea.y * ea.y + etb.x * etb.x + etb.y * etb.y;
    if den > 0.0 { num / den } else { f64::INFINITY }
}

/// `|E a|²` on the first two coordinates. One per old feature, reused for
/// every query against that keyframe.
fn essential_xy2(e: &Matrix3<f64>, a: &Vector3<f64>) -> f64 {
    let ea = e * a;
    ea.x * ea.x + ea.y * ea.y
}

/// Same distance as [`sampson`], with `l = Eᵀ x_query` and `|E a|_xy²` already known.
fn sampson_precomputed(a: &Vector3<f64>, l: &Vector3<f64>, ea_xy2: f64) -> f64 {
    let num = a.dot(l).powi(2);
    let den = ea_xy2 + l.x * l.x + l.y * l.y;
    if den > 0.0 { num / den } else { f64::INFINITY }
}

/// The Sampson distance is `num / (|E a|_xy² + |l|_xy²)`. `|E a|_xy²` is at
/// most `ea_xy2_max` for the features in this keyframe, so
/// `num / (ea_xy2_max + |l|_xy²)` is a lower bound. When that bound is above
/// the threshold, every feature in the set is above it too, and the exact
/// test would reject them. The slack is so a value sitting on the threshold
/// is left for the exact test.
fn sampson_rejected_for_every_candidate(num: f64, ea_xy2_max: f64, lxy2: f64, thr: f64) -> bool {
    let den_max = ea_xy2_max + lxy2;
    if !(den_max.is_finite() && den_max > 0.0) {
        return num > 0.0;
    }
    num > thr * den_max * (1.0 + 1e-8)
}

fn skew(t: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -t.z, t.y, t.z, 0.0, -t.x, -t.y, t.x, 0.0)
}

/// Features of `new` and `old` that no map point has yet and that look alike:
/// `(new feature, old feature)`. Both poses are known, so each feature competes
/// only with those on its epipolar line; the best Hamming match must pass a ratio
/// test against the second best on the line.
fn epipolar_matches(k: &CameraIntrinsics, new: &KeyFrame, old: &KeyFrame) -> Vec<(usize, usize)> {
    let f = 0.5 * (k.fx + k.fy);
    let epi_thr = (EPIPOLAR_PX / f).powi(2);
    let norm = |x: f64, y: f64| Vector3::new((x - k.cx) / k.fx, (y - k.cy) / k.fy, 1.0);
    let new_pose = keyframe_world_to_camera(&new.pose);
    let old_pose = keyframe_world_to_camera(&old.pose);
    // Relative pose old -> new, and its essential matrix.
    let r = new_pose.rotation_matrix() * old_pose.rotation_matrix().transpose();
    let t = new_pose.translation - r * old_pose.translation;
    let e = skew(&t) * r;

    let free = |m: &Vec<Option<u64>>, i: usize| m.get(i).is_some_and(|x| x.is_none());
    let old_free: Vec<(usize, Vector3<f64>, f64)> = old
        .descriptors
        .descriptors
        .iter()
        .enumerate()
        .filter(|(i, _)| free(&old.map_points, *i))
        .map(|(i, d)| {
            let xt = norm(d.keypoint.x, d.keypoint.y);
            let ea_xy2 = essential_xy2(&e, &xt);
            (i, xt, ea_xy2)
        })
        .collect();
    let ea_xy2_max = old_free.iter().map(|(_, _, ea)| *ea).fold(0.0, f64::max);
    // Best old feature for each new one; then each old feature is
    // kept by its closest new feature.
    let mut best_for_old: Vec<Option<(u32, usize)>> = vec![None; old.descriptors.descriptors.len()];
    for (qi, dq) in new.descriptors.descriptors.iter().enumerate() {
        if !free(&new.map_points, qi) {
            continue;
        }
        let xq = norm(dq.keypoint.x, dq.keypoint.y);
        let l = e.transpose() * xq;
        let lxy2 = l.x * l.x + l.y * l.y;
        let mut best = (u32::MAX, usize::MAX);
        let mut second = u32::MAX;
        for (ti, xt, ea_xy2) in &old_free {
            let num = xt.dot(&l).powi(2);
            if sampson_rejected_for_every_candidate(num, ea_xy2_max, lxy2, epi_thr) {
                continue;
            }
            if sampson_precomputed(xt, &l, *ea_xy2) > epi_thr {
                continue;
            }
            let d = hamming_distance(&dq.data, &old.descriptors.descriptors[*ti].data);
            if d < best.0 {
                second = best.0;
                best = (d, *ti);
            } else if d < second {
                second = d;
            }
        }
        if best.0 > MAX_TRIANGULATION_HAMMING {
            continue;
        }
        if second != u32::MAX && best.0 as f64 > TRIANGULATION_RATIO * second as f64 {
            continue;
        }
        let slot = &mut best_for_old[best.1];
        if slot.is_none_or(|(d, _)| best.0 < d) {
            *slot = Some((best.0, qi));
        }
    }
    best_for_old
        .iter()
        .enumerate()
        .filter_map(|(ti, s)| s.map(|(_, qi)| (qi, ti)))
        .collect()
}

/// A feature of a keyframe that may show a new map point.
struct View {
    keyframe: usize,
    feature: usize,
    pose: Pose,
    centre: Vector3<f64>,
    uv: Point2<f64>,
    /// See [`feature_sigma`].
    sigma: f64,
}

impl View {
    fn new(keyframe: &KeyFrame, feature: usize) -> Self {
        let kp = &keyframe.descriptors.descriptors[feature].keypoint;
        Self {
            keyframe: keyframe.id as usize,
            feature,
            pose: keyframe_world_to_camera(&keyframe.pose),
            centre: keyframe.pose.position.cast::<f64>().coords,
            uv: Point2::new(kp.x, kp.y),
            sigma: feature_sigma(kp),
        }
    }

    fn sees(&self, k: &CameraIntrinsics, x: &Vector3<f64>) -> bool {
        reprojection_px(k, &self.pose, x, &self.uv) <= TRIANGULATION_REPROJ_SIGMAS * self.sigma
    }
}

/// The point closest to the viewing rays, then the one with the smallest squared
/// reprojection error over `views`.
fn triangulate_views(k: &CameraIntrinsics, views: &[&View]) -> Option<Vector3<f64>> {
    let mut a = Matrix3::<f64>::zeros();
    let mut b = Vector3::<f64>::zeros();
    for v in views {
        let ray = Vector3::new((v.uv.x - k.cx) / k.fx, (v.uv.y - k.cy) / k.fy, 1.0);
        let ray = (v.pose.rotation.inverse() * ray).normalize();
        let across = Matrix3::identity() - ray * ray.transpose();
        a += across;
        b += across * v.centre;
    }
    let mut x = a.try_inverse()? * b;
    for _ in 0..5 {
        let mut h = Matrix3::<f64>::zeros();
        let mut g = Vector3::<f64>::zeros();
        for v in views {
            let c = v.pose.rotation * x + v.pose.translation;
            if c.z <= 1e-9 {
                return None;
            }
            let j = projection_jacobian(k, &c) / v.sigma * v.pose.rotation_matrix();
            let r = Vector2::new(
                k.fx * c.x / c.z + k.cx - v.uv.x,
                k.fy * c.y / c.z + k.cy - v.uv.y,
            ) / v.sigma;
            h += j.transpose() * j;
            g += j.transpose() * r;
        }
        x -= h.try_inverse()? * g;
    }
    x.iter().all(|c| c.is_finite()).then_some(x)
}

/// The largest angle between the rays from two of the views to `x`, in standard
/// deviations of that angle.
fn widest_parallax(k: &CameraIntrinsics, x: &Vector3<f64>, views: &[&View]) -> f64 {
    let mut widest = 0.0f64;
    for (i, a) in views.iter().enumerate() {
        for b in &views[..i] {
            let sigma = a.sigma.hypot(b.sigma) / k.fx;
            widest = widest.max((x - a.centre).angle(&(x - b.centre)) / sigma);
        }
    }
    widest
}

/// The point that `new` shows, from the features of other keyframes that look like it,
/// and those of them that agree on it. Each of them gives a point together with `new`,
/// and the one that most of the others agree with wins.
fn triangulate_track<'a>(
    k: &CameraIntrinsics,
    new: &'a View,
    others: &'a [View],
) -> Option<(Vector3<f64>, Vec<&'a View>)> {
    let mut best: Option<(usize, f64, Vec<&View>)> = None;
    for other in others {
        let Some(x) = triangulate_views(k, &[new, other]) else {
            continue;
        };
        if !new.sees(k, &x) || !other.sees(k, &x) {
            continue;
        }
        let agree: Vec<&View> = others.iter().filter(|v| v.sees(k, &x)).collect();
        let angle = (x - new.centre).angle(&(x - other.centre));
        if best
            .as_ref()
            .is_none_or(|b| (agree.len(), angle) > (b.0, b.1))
        {
            best = Some((agree.len(), angle, agree));
        }
    }
    let (_, _, mut views) = best?;
    views.push(new);
    let x = triangulate_views(k, &views)?;
    views.iter().all(|v| v.sees(k, &x)).then_some((x, views))
}

/// Monocular map extension: triangulate new map points between the newest
/// keyframe and up to `neighbours` keyframes before it, from features that
/// no keyframe has linked to a map point yet. Returns the map indices of
/// the created points.
///
/// A feature is looked for in all these keyframes (see [`epipolar_matches`]), and
/// all that agree on the point observe it from the start. It must reproject within
/// [`TRIANGULATION_REPROJ_SIGMAS`] in each of them, lie in front of them, and have
/// enough parallax: see [`MIN_PARALLAX_SIGMAS`] and [`MIN_USUAL_PARALLAX_SIGMAS`].
pub(crate) fn triangulate_new_points(
    k: &CameraIntrinsics,
    map: &mut WorldMap,
    neighbours: usize,
) -> Vec<usize> {
    let Some(new_idx) = map.keyframes.len().checked_sub(1) else {
        return Vec::new();
    };
    let Some(usual_depth) = keyframe_median_depth(map, new_idx) else {
        return Vec::new();
    };
    let new_kf = Arc::clone(&map.keyframes[new_idx]);
    let new = new_kf.read().unwrap_or_else(|e| e.into_inner());
    // For each feature of the new keyframe, those of the others that look like it.
    let mut tracks: Vec<Vec<View>> = (0..new.map_points.len()).map(|_| Vec::new()).collect();
    let same_part = map.keyframes_of(map.part_of(new_idx));
    let others: Vec<usize> = same_part
        .into_iter()
        .rev()
        .skip(1)
        .take(neighbours)
        .collect();
    let new_view: &KeyFrame = &new;
    let matches: Vec<Vec<(usize, View)>> = others
        .par_iter()
        .map(|&old_idx| {
            let Some(old_depth) = keyframe_median_depth(map, old_idx) else {
                return Vec::new();
            };
            let old = map.keyframes[old_idx]
                .read()
                .unwrap_or_else(|e| e.into_inner());
            // Too short a baseline for this pair to triangulate anything.
            let baseline = (new_view.pose.position - old.pose.position).norm() as f64;
            if baseline / old_depth < 0.01 {
                return Vec::new();
            }
            epipolar_matches(k, new_view, &old)
                .into_iter()
                .map(|(qi, ti)| (qi, View::new(&old, ti)))
                .collect()
        })
        .collect();
    for (qi, view) in matches.into_iter().flatten() {
        tracks[qi].push(view);
    }
    let mut found = Vec::new();
    for (qi, track) in tracks.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
        let first = View::new(&new, qi);
        let Some((x, views)) = triangulate_track(k, &first, track) else {
            continue;
        };
        let usual = first.centre + (x - first.centre).normalize() * usual_depth;
        if widest_parallax(k, &x, &views) < MIN_PARALLAX_SIGMAS
            || widest_parallax(k, &usual, &views) < MIN_USUAL_PARALLAX_SIGMAS
        {
            continue;
        }
        let seen: Vec<_> = views.iter().map(|v| (v.keyframe, v.feature)).collect();
        found.push((x, new.descriptors.descriptors[qi].data.clone(), seen));
    }
    drop(new);

    let mut created = Vec::new();
    for (x, descriptor, seen) in found {
        let idx = map.points.len();
        let mut mp = MapPoint::new(idx as u64, Point3::from(x.cast::<f32>()), descriptor);
        for (kf, feature) in seen {
            let mut kf_w = map.keyframes[kf].write().unwrap_or_else(|e| e.into_inner());
            kf_w.map_points[feature] = Some(idx as u64);
            mp.observations.push((kf as u64, feature));
        }
        map.add_point(mp);
        created.push(idx);
    }
    created
}

fn read_point(map: &WorldMap, i: usize) -> std::sync::RwLockReadGuard<'_, MapPoint> {
    map.points[i].read().unwrap_or_else(|e| e.into_inner())
}

fn write_point(map: &WorldMap, i: usize) -> std::sync::RwLockWriteGuard<'_, MapPoint> {
    map.points[i].write().unwrap_or_else(|e| e.into_inner())
}

/// Move every observation of `drop` onto `keep`, and clear `drop`.
///
/// A keyframe that already observes `keep` cannot observe it twice, so
/// `drop`'s feature there is unlinked instead of transferred. Returns nothing;
/// the caller culls `drop` once it has no observations.
pub(crate) fn merge_into(map: &mut WorldMap, keep: usize, drop_at: usize) {
    if keep == drop_at || keep >= map.points.len() || drop_at >= map.points.len() {
        return;
    }
    let obs = {
        let mut dropped = write_point(map, drop_at);
        std::mem::take(&mut dropped.observations)
    };
    for (kf_id, kp_idx) in obs {
        let Some(kf) = map.keyframes.get(kf_id as usize) else {
            continue;
        };
        let mut kf = kf.write().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = kf.map_points.get_mut(kp_idx) else {
            continue;
        };
        if *slot != Some(drop_at as u64) {
            continue;
        }
        let keep_observes = read_point(map, keep)
            .observations
            .iter()
            .any(|(k, _)| *k == kf_id);
        if keep_observes {
            *slot = None;
        } else {
            *slot = Some(keep as u64);
            drop(kf);
            write_point(map, keep).observations.push((kf_id, kp_idx));
        }
    }
}

/// Fuse map points into keyframe `kf_index`.
///
/// Every map point is projected into the keyframe. When the projection lands
/// within [`FUSE_PX`] of a feature with a similar descriptor:
///
/// * the feature has no point yet, and the projected point is not already in
///   this keyframe: the feature becomes another observation of that point;
/// * the feature belongs to a different point: the two are the same corner
///   (a second pyramid level, or a point triangulated again), and the one
///   with fewer observations is merged into the other.
///
/// One point is fused to one feature, the closest acceptable one. Returns how
/// many features were attached or merged.
pub(crate) fn fuse_keyframe(k: &CameraIntrinsics, map: &mut WorldMap, kf_index: usize) -> usize {
    let all: Vec<usize> = (0..map.points.len()).collect();
    fuse_points(k, map, kf_index, &all)
}

/// [`fuse_keyframe`] for some of the map points, given by index.
pub(crate) fn fuse_points(
    k: &CameraIntrinsics,
    map: &mut WorldMap,
    kf_index: usize,
    points: &[usize],
) -> usize {
    if kf_index >= map.keyframes.len() || map.points.is_empty() {
        return 0;
    }
    let (pose, kf_id, features, linked) = {
        let kf = map.keyframes[kf_index]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        (
            keyframe_world_to_camera(&kf.pose),
            kf.id,
            Arc::clone(&kf.descriptors),
            kf.map_points.clone(),
        )
    };
    if features.is_empty() {
        return 0;
    }
    let features = &features.descriptors;
    let at: Vec<Point2<f64>> = features
        .iter()
        .map(|d| Point2::new(d.keypoint.x, d.keypoint.y))
        .collect();
    let grid = FeatureGrid::new(&at, FUSE_PX);
    let all: Vec<usize> = (0..features.len()).collect();

    let mut seen_here = vec![false; map.points.len()];
    for id in linked.iter().flatten() {
        if let Some(slot) = seen_here.get_mut(*id as usize) {
            *slot = true;
        }
    }

    struct Cand {
        point: usize,
        feat: usize,
        ham: u32,
        dist: f64,
    }
    let mut cands = Vec::new();
    for &pi in points {
        let point = read_point(map, pi);
        if point.observations.is_empty() {
            continue;
        }
        let Some(uv) = project(k, &pose, &point.world_pos.coords.cast::<f64>()) else {
            continue;
        };
        let mut best: Option<Cand> = None;
        let near = grid.iter().flat_map(|grid| grid.rows_near(&uv));
        let near = near.chain(grid.is_none().then_some(all.as_slice()));
        for &fi in near.flatten() {
            if linked.get(fi).copied().flatten() == Some(pi as u64) {
                continue;
            }
            let dist = (at[fi] - uv).norm();
            if dist > FUSE_PX {
                continue;
            }
            let ham = hamming_distance(&point.descriptor, &features[fi].data);
            if ham > FUSE_HAMMING {
                continue;
            }
            let better = match &best {
                None => true,
                Some(b) => (ham, dist, fi) < (b.ham, b.dist, b.feat),
            };
            if better {
                best = Some(Cand {
                    point: pi,
                    feat: fi,
                    ham,
                    dist,
                });
            }
        }
        if let Some(c) = best {
            cands.push(c);
        }
    }
    cands.sort_by(|a, b| a.ham.cmp(&b.ham).then(a.dist.total_cmp(&b.dist)));

    let mut used_point = vec![false; map.points.len()];
    let mut used_feat = vec![false; features.len()];
    let mut fused = 0usize;
    for c in cands {
        if used_feat[c.feat] || used_point[c.point] {
            continue;
        }
        let live = map.keyframes[kf_index]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .map_points
            .get(c.feat)
            .copied()
            .flatten();
        match live {
            Some(other) if other as usize != c.point && (other as usize) < map.points.len() => {
                if used_point[other as usize] {
                    continue;
                }
                let (keep, drop_at) = {
                    let na = read_point(map, c.point).observations.len();
                    let nb = read_point(map, other as usize).observations.len();
                    if nb > na || (nb == na && (other as usize) < c.point) {
                        (other as usize, c.point)
                    } else {
                        (c.point, other as usize)
                    }
                };
                merge_into(map, keep, drop_at);
                used_point[drop_at] = true;
                used_feat[c.feat] = true;
                fused += 1;
            }
            None if !seen_here[c.point] => {
                write_point(map, c.point).observations.push((kf_id, c.feat));
                map.keyframes[kf_index]
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .map_points[c.feat] = Some(c.point as u64);
                seen_here[c.point] = true;
                used_feat[c.feat] = true;
                fused += 1;
            }
            _ => {}
        }
    }
    fused
}

/// Remove map points that were never seen again, and compact the map.
///
/// A point with no observations (merged, or every observation rejected) is
/// removed immediately. A point that still has fewer than `min_obs`
/// observations [`CULL_MIN_AGE`] keyframes after the one it was born in is
/// removed too, unless its depth was measured. Monocular tracking passes 3: a
/// point is born from a triangulated pair and has to be seen from one more
/// keyframe. A depth point is already a metric landmark, and both merging
/// neighbours and dropping points that lacked a second view made the 20-frame
/// sweep drift (2.9 cm / 0.39° to about 5 cm / 0.7°).
///
/// Surviving points keep [`MapPoint::created_at`] and receive a new [`MapPoint::id`]
/// equal to their new index. Keyframe slots are rewritten to match, and the
/// descriptor cache is dropped.
pub(crate) fn cull_under_observed(map: &mut WorldMap, min_obs: usize) -> usize {
    let newest = match map.keyframes.len().checked_sub(1) {
        Some(n) => n as u64,
        None => return 0,
    };
    let mut drop_point = vec![false; map.points.len()];
    for i in 0..map.points.len() {
        let point = read_point(map, i);
        if point.observations.is_empty()
            || (point.depth_m.is_none()
                && newest.saturating_sub(point.born_kf) >= CULL_MIN_AGE
                && point.observations.len() < min_obs)
        {
            drop_point[i] = true;
        }
    }
    let n_drop = drop_point.iter().filter(|d| **d).count();
    if n_drop == 0 {
        return 0;
    }

    for (i, go) in drop_point.iter().copied().enumerate() {
        if !go {
            continue;
        }
        let obs = std::mem::take(&mut write_point(map, i).observations);
        for (kf_id, kp_idx) in obs {
            let Some(kf) = map.keyframes.get(kf_id as usize) else {
                continue;
            };
            let mut kf = kf.write().unwrap_or_else(|e| e.into_inner());
            if kf.map_points.get(kp_idx).copied().flatten() == Some(i as u64) {
                kf.map_points[kp_idx] = None;
            }
        }
    }

    let mut new_index = vec![None; map.points.len()];
    let mut kept = Vec::with_capacity(map.points.len() - n_drop);
    for (i, point) in map.points.drain(..).enumerate() {
        if drop_point[i] {
            continue;
        }
        {
            let mut p = point.write().unwrap_or_else(|e| e.into_inner());
            p.id = kept.len() as u64;
        }
        new_index[i] = Some(kept.len());
        kept.push(point);
    }
    map.points = kept;
    map.descriptor_cache = None;
    map.descriptor_cache_len = 0;

    for kf in &map.keyframes {
        let mut kf = kf.write().unwrap_or_else(|e| e.into_inner());
        for slot in &mut kf.map_points {
            if let Some(id) = *slot {
                *slot = new_index
                    .get(id as usize)
                    .copied()
                    .flatten()
                    .map(|n| n as u64);
            }
        }
    }
    n_drop
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::MapExt;
    use crate::types::KeyFrame;
    use cv_core::{Descriptor, Descriptors, FrameConvention, KeyPoint, KeyPoints};
    use std::sync::{Arc, RwLock};

    fn intrinsics() -> CameraIntrinsics {
        CameraIntrinsics::new(100.0, 100.0, 50.0, 50.0, 100, 100)
    }

    fn identity_pose() -> TypedPose {
        TypedPose::new(
            Point3::origin(),
            nalgebra::Matrix3::identity(),
            FrameConvention::opencv(),
        )
    }

    fn add_born(map: &mut WorldMap, pos: Point3<f32>, byte: u8, obs: &[(u64, usize)]) -> usize {
        let mut mp = MapPoint::new(0, pos, vec![byte; 32]);
        mp.observations = obs.to_vec();
        map.add_point(mp);
        map.points.len() - 1
    }

    fn push_kf(map: &mut WorldMap, id: u64, feats: &[(f64, f64, u8)], links: &[Option<u64>]) {
        let mut descs = Descriptors::new();
        for &(x, y, byte) in feats {
            descs.push(Descriptor::new(vec![byte; 32], KeyPoint::new(x, y)));
        }
        let kps = KeyPoints {
            keypoints: descs.descriptors.iter().map(|d| d.keypoint).collect(),
        };
        let mut kf = KeyFrame::new(id, identity_pose(), kps, descs);
        assert_eq!(
            kf.map_points.len(),
            links.len(),
            "test keyframe built with one slot per feature"
        );
        kf.map_points = links.to_vec();
        map.keyframes.push(Arc::new(RwLock::new(kf)));
    }

    /// Every keyframe slot points at the point that lists that observation,
    /// and every observation has a slot. This is the invariant compaction
    /// has to keep: `id` is the index, and the two sides name each other.
    fn assert_links(map: &WorldMap) {
        for (i, point) in map.points.iter().enumerate() {
            let point = point.read().unwrap();
            assert_eq!(point.id, i as u64);
            for &(kf_id, kp_idx) in &point.observations {
                let kf = map.keyframes[kf_id as usize].read().unwrap();
                assert_eq!(kf.map_points[kp_idx], Some(i as u64));
            }
        }
        for kf in &map.keyframes {
            let kf = kf.read().unwrap();
            for (kp_idx, slot) in kf.map_points.iter().enumerate() {
                if let Some(id) = *slot {
                    let point = map.points[id as usize].read().unwrap();
                    assert!(
                        point
                            .observations
                            .iter()
                            .any(|&(k, i)| k == kf.id && i == kp_idx),
                        "keyframe {} feature {kp_idx} points at {id}, which does not list it",
                        kf.id
                    );
                }
            }
        }
    }

    #[test]
    fn matches_are_mutual_and_distinct() {
        let bits =
            |n: usize| -> Vec<u8> { (0..32).map(|i| if i * 8 < n { 0xff } else { 0 }).collect() };
        let (zero, near, far) = (bits(0), bits(16), bits(200));
        // The first query is closest to point 5, but the second is closer still.
        let points = [(5, near.as_slice()), (9, far.as_slice())];
        let query = [zero.as_slice(), near.as_slice()];
        assert_eq!(match_descriptors(&query, &points), [(5, 1)]);
        // Two points alike: no way to tell which.
        let points = [(5, near.as_slice()), (6, near.as_slice())];
        assert!(match_descriptors(&query, &points).is_empty());
        assert!(match_descriptors(&query, &[]).is_empty());
        assert!(match_descriptors(&[], &points).is_empty());
    }

    #[test]
    fn unequal_lengths_are_not_a_zero_distance_match() {
        let short = [0u8; 8];
        let mut long = [0u8; 32];
        long[8..].fill(0xff);
        let d = hamming_distance(&short, &long);
        for cap in [
            FUSE_HAMMING,
            MAX_TRIANGULATION_HAMMING,
            MAX_PROJECTION_HAMMING,
        ] {
            assert!(d > cap, "mixed-length Hamming was {d}, not above {cap}");
        }
    }

    /// Whatever the radius, the grid leaves out nothing that is within it.
    #[test]
    fn the_grid_finds_every_feature_within_the_radius() {
        let at = |i: usize| {
            let turn = i as f64 * 2.399_963;
            let far = 3.0 * (i as f64).sqrt();
            Point2::new(320.0 + far * turn.cos(), 240.0 + far * turn.sin())
        };
        let mut features: Vec<_> = (0..400).map(at).collect();
        // On the borders between cells, too.
        features.extend((0..40).map(|i| Point2::new(200.0 + 5.0 * i as f64, 235.0)));
        for radius in [3.0, 5.0, 20.0, 60.0, 1000.0] {
            let grid = FeatureGrid::new(&features, radius).expect("a grid");
            let far_away = [Point2::new(-900.0, 240.0), Point2::new(320.0, 1e7)];
            let on_a_border = (0..80).map(|i| Point2::new(195.0 + 5.0 * i as f64, 240.0));
            for query in (0..500).map(at).chain(on_a_border).chain(far_away) {
                let within = |i: &usize| (features[*i] - query).norm() <= radius;
                let mut found: Vec<usize> = grid.rows_near(&query).flatten().copied().collect();
                found.sort_unstable();
                found.retain(within);
                let expected: Vec<usize> = (0..features.len()).filter(within).collect();
                assert_eq!(found, expected, "radius {radius}, around {query}");
            }
        }
        assert!(FeatureGrid::new(&features, 0.0).is_none());
        assert!(FeatureGrid::new(&[], 5.0).is_none());
        for useless in [Point2::new(f64::NAN, 0.0), Point2::new(1e12, 0.0)] {
            features.push(useless);
            assert!(FeatureGrid::new(&features, 5.0).is_none(), "{useless}");
            features.pop();
        }
    }

    /// Two in-window keypoints with the same descriptor sit in different
    /// cells, and the higher index is in the cell visited first. The match
    /// is still the lower index, and a keypoint outside the radius is not.
    #[test]
    fn projection_grid_keeps_the_lower_index_on_a_tie() {
        let mut map = WorldMap::new();
        // (0, 0, 5) projects to the principal point (50, 50).
        add_born(&mut map, Point3::new(0.0, 0.0, 5.0), 7, &[]);
        let radius = 4.0;
        let mut descs = Descriptors::new();
        // x = 53.5 is the next cell; x = 46.5 is the previous one. Both are
        // 3.5 px from the projection. Index 1 is visited first.
        descs.push(Descriptor::new(vec![7; 32], KeyPoint::new(53.5, 50.0)));
        descs.push(Descriptor::new(vec![7; 32], KeyPoint::new(46.5, 50.0)));
        descs.push(Descriptor::new(vec![7; 32], KeyPoint::new(90.0, 50.0)));
        let pose = keyframe_world_to_camera(&identity_pose());
        let pairs = match_by_projection(&intrinsics(), &descs, &map, None, &pose, radius);
        assert_eq!(
            pairs,
            vec![(0, 0)],
            "lower index must win an equal Hamming: {pairs:?}"
        );
    }

    /// Points 0-3 and 4 are seen by keyframe 0, 4-6 by keyframe 1 and 7 by
    /// keyframe 2. Tracking 0-3 and 7 is three votes or more for keyframe 0,
    /// and one, which may be a wrong match, for keyframe 2.
    #[test]
    fn the_local_map_is_what_the_voted_keyframes_see() {
        let mut map = WorldMap::new();
        let seen_by: [&[(u64, usize)]; 8] = [
            &[(0, 0)],
            &[(0, 1)],
            &[(0, 2)],
            &[(0, 3)],
            &[(0, 4), (1, 0)],
            &[(1, 1)],
            &[(1, 2)],
            &[(2, 0)],
        ];
        for obs in seen_by {
            add_born(&mut map, Point3::new(0.0, 0.0, 5.0), 1, obs);
        }
        let feature = (50.0, 50.0, 1);
        push_kf(&mut map, 0, &[feature; 5], &[0, 1, 2, 3, 4].map(Some));
        push_kf(&mut map, 1, &[feature; 3], &[4, 5, 6].map(Some));
        push_kf(&mut map, 2, &[feature; 1], &[Some(7)]);
        assert_links(&map);

        let of = |ids: &[usize]| {
            let tracked: Vec<_> = ids.iter().map(|&i| Arc::clone(&map.points[i])).collect();
            local_points(&map, &tracked)
        };
        assert_eq!(of(&[0, 1, 2, 3, 7]), [0, 1, 2, 3, 4]);
        assert_eq!(of(&[1, 2, 4, 5, 6]), [0, 1, 2, 3, 4, 5, 6]);
        assert!(of(&[0, 7]).is_empty());
        assert!(of(&[]).is_empty());
    }

    #[test]
    fn a_point_never_reobserved_is_removed_and_survivors_are_renumbered() {
        let mut map = WorldMap::new();
        // Born at keyframe 0, then seen twice more.
        let a = add_born(&mut map, Point3::new(0.0, 0.0, 5.0), 1, &[(0, 0)]);
        write_point(&map, a).observations.extend([(1, 0), (2, 0)]);
        // Born at keyframe 0 and never seen again.
        let _b = add_born(&mut map, Point3::new(1.0, 0.0, 5.0), 2, &[(0, 1)]);
        // Born at the newest keyframe: too young to remove, one observation.
        let c = add_born(&mut map, Point3::new(0.0, 1.0, 5.0), 3, &[(2, 1)]);
        push_kf(
            &mut map,
            0,
            &[(50.0, 50.0, 1), (60.0, 50.0, 2)],
            &[Some(0), Some(1)],
        );
        push_kf(&mut map, 1, &[(50.0, 50.0, 1)], &[Some(0)]);
        push_kf(
            &mut map,
            2,
            &[(50.0, 50.0, 1), (40.0, 50.0, 3)],
            &[Some(0), Some(2)],
        );
        let _ = map.descriptor_bytes();

        let removed = cull_under_observed(&mut map, 2);
        assert_eq!(removed, 1);
        assert_eq!(map.points.len(), 2);
        assert!(
            map.descriptor_cache.is_none(),
            "compaction must drop the cache"
        );
        let bytes = map.descriptor_bytes();
        assert_eq!(bytes[0], 1, "the reobserved point stays first");
        assert_eq!(bytes[32], 3, "the young point slides into the hole");
        assert_eq!(read_point(&map, 0).created_at, 0);
        assert_eq!(read_point(&map, 1).created_at, c as u64);
        assert_eq!(read_point(&map, 1).id, 1);
        assert_links(&map);
    }

    #[test]
    fn a_reobserved_point_stays_and_a_young_one_is_not_judged_yet() {
        let mut map = WorldMap::new();
        // Two observations, born at 0. Monocular rule (min 3) removes it once
        // two further keyframes have passed: it never earned a third view.
        add_born(&mut map, Point3::new(0.0, 0.0, 5.0), 1, &[(0, 0)]);
        write_point(&map, 0).observations.push((1, 0));
        // Born at keyframe 1, so with the newest keyframe at 2 it is one
        // keyframe old and must be kept even with two observations. The later
        // observation is recorded after birth, or born_kf would be the newer
        // keyframe and the age check would not be what this test claims.
        let young = add_born(&mut map, Point3::new(0.2, 0.0, 5.0), 2, &[(1, 1)]);
        write_point(&map, young).observations.push((2, 0));
        push_kf(&mut map, 0, &[(50.0, 50.0, 1)], &[Some(0)]);
        push_kf(
            &mut map,
            1,
            &[(50.0, 50.0, 1), (55.0, 50.0, 2)],
            &[Some(0), Some(1)],
        );
        push_kf(&mut map, 2, &[(52.0, 50.0, 2)], &[Some(1)]);

        assert_eq!(cull_under_observed(&mut map, 3), 1);
        assert_eq!(map.points.len(), 1);
        assert_eq!(read_point(&map, 0).created_at, 1);
        assert_links(&map);
    }

    /// One frame without a depth image makes the monocular rules run on an RGB-D map. A
    /// point with a measured depth needs no second view, but one without any observation
    /// is of no use either.
    #[test]
    fn a_point_with_a_measured_depth_stays_after_one_view() {
        let mut map = WorldMap::new();
        for (byte, depth, obs) in [
            (1, Some(5.0), &[(0, 0)][..]),
            (2, None, &[(0, 1)]),
            (3, Some(5.0), &[]),
        ] {
            let i = add_born(&mut map, Point3::new(0.0, 0.0, 5.0), byte, obs);
            write_point(&map, i).depth_m = depth;
        }
        let seen = [(50.0, 50.0, 1), (60.0, 50.0, 2)];
        push_kf(&mut map, 0, &seen, &[Some(0), Some(1)]);
        for id in 1..4 {
            push_kf(&mut map, id, &[], &[]);
        }

        assert_eq!(cull_under_observed(&mut map, 3), 2);
        assert_eq!(map.points.len(), 1);
        assert_eq!(read_point(&map, 0).created_at, 0);
        assert_links(&map);
    }

    #[test]
    fn an_unmatched_feature_adopts_the_point_that_projects_onto_it() {
        let mut map = WorldMap::new();
        // (0, 0, 5) projects to the principal point (50, 50).
        add_born(&mut map, Point3::new(0.0, 0.0, 5.0), 7, &[(0, 0)]);
        // Twenty pixels away: 100 * 1/5 = 20, so u = 70. Must not be fused.
        add_born(&mut map, Point3::new(1.0, 0.0, 5.0), 7, &[(0, 1)]);
        push_kf(
            &mut map,
            0,
            &[(50.0, 50.0, 7), (70.0, 50.0, 7)],
            &[Some(0), Some(1)],
        );
        push_kf(&mut map, 1, &[(50.0, 50.0, 7)], &[None]);

        assert_eq!(fuse_keyframe(&intrinsics(), &mut map, 1), 1);
        let obs = read_point(&map, 0).observations.clone();
        assert!(
            obs.contains(&(1, 0)),
            "the feature became an observation: {obs:?}"
        );
        assert_eq!(read_point(&map, 1).observations.len(), 1);
        assert_eq!(map.keyframes[1].read().unwrap().map_points[0], Some(0),);
        assert_links(&map);
    }

    #[test]
    fn two_points_on_the_same_corner_become_one() {
        let mut map = WorldMap::new();
        // A at the principal point. B is 0.05 m to the side at depth 5:
        // 100 * 0.05/5 = 1 px, so it lands on A's feature and A lands on B's
        // (2 px away). Same descriptor, so they are one corner seen twice.
        add_born(&mut map, Point3::new(0.0, 0.0, 5.0), 4, &[(0, 0)]);
        add_born(&mut map, Point3::new(0.05, 0.0, 5.0), 4, &[(0, 1)]);
        push_kf(
            &mut map,
            0,
            &[(50.0, 50.0, 4), (52.0, 50.0, 4)],
            &[Some(0), Some(1)],
        );

        assert_eq!(fuse_keyframe(&intrinsics(), &mut map, 0), 1);
        assert_eq!(cull_under_observed(&mut map, 2), 1);
        assert_eq!(map.points.len(), 1);
        assert_eq!(read_point(&map, 0).created_at, 0, "the older point is kept");
        let linked = map.keyframes[0].read().unwrap().map_points.clone();
        assert_eq!(linked.iter().filter(|s| s.is_some()).count(), 1);
        assert_links(&map);
    }

    #[test]
    fn epipolar_gate_keeps_every_sampson_inlier() {
        let e = Matrix3::new(0.0, -0.2, 0.05, 0.2, 0.0, -0.4, -0.05, 0.4, 0.0);
        let thr = (EPIPOLAR_PX / 100.0).powi(2);
        let mut pts = Vec::new();
        for i in 0..30 {
            for j in 0..30 {
                pts.push(Vector3::new(
                    (i as f64 - 15.0) / 40.0,
                    (j as f64 - 15.0) / 40.0,
                    1.0,
                ));
            }
        }
        let ea: Vec<f64> = pts.iter().map(|a| essential_xy2(&e, a)).collect();
        let ea_max = ea.iter().copied().fold(0.0, f64::max);
        let queries = [
            Vector3::new(0.1, -0.2, 1.0),
            Vector3::new(-0.4, 0.3, 1.0),
            Vector3::new(0.0, 0.0, 1.0),
        ];
        for b in queries {
            let l = e.transpose() * b;
            let lxy2 = l.x * l.x + l.y * l.y;
            for (a, ea_xy2) in pts.iter().zip(ea.iter()) {
                let exact = sampson(&e, a, &b);
                let pre = sampson_precomputed(a, &l, *ea_xy2);
                assert!(
                    (exact - pre).abs() < 1e-9 || (exact.is_infinite() && pre.is_infinite()),
                    "precomputed Sampson {pre} != {exact}"
                );
                let num = a.dot(&l).powi(2);
                if sampson_rejected_for_every_candidate(num, ea_max, lxy2, thr) {
                    assert!(
                        exact > thr,
                        "the gate dropped a point whose Sampson distance is {exact} (threshold {thr})"
                    );
                }
            }
        }
    }

    /// Things in a room, a camera that sees them with noise, and a map of what it saw.
    struct Room {
        k: CameraIntrinsics,
        things: Vec<Vector3<f64>>,
        looks: Vec<Vec<u8>>,
        random: Box<dyn FnMut() -> f64>,
        map: WorldMap,
    }

    impl Room {
        /// Three metres deep in the mean. The map has the first `known` things.
        fn new(things: usize, known: usize) -> Self {
            let mut state = 7u64;
            let mut random: Box<dyn FnMut() -> f64> = Box::new(move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as f64 / 2f64.powi(31)
            });
            let things: Vec<_> = (0..things)
                .map(|_| {
                    let z = 2.0 + 2.0 * random();
                    Vector3::new(z * (random() - 0.5), 0.8 * z * (random() - 0.5), z)
                })
                .collect();
            let mut look = || (0..32).map(|_| (256.0 * random()) as u8).collect();
            let looks: Vec<Vec<u8>> = things.iter().map(|_| look()).collect();
            let mut map = WorldMap::new();
            for (x, look) in things.iter().zip(&looks).take(known) {
                map.add_point(MapPoint::new(0, x.cast::<f32>().into(), look.clone()));
            }
            Self {
                k: CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480),
                things,
                looks,
                random,
                map,
            }
        }

        /// What the camera sees: feature `i` is thing `i`, on the pyramid level where a
        /// pixel has the size `sigma`.
        fn see(&mut self, pose: &Pose, sigma: f64) -> Descriptors {
            let mut frame = Descriptors::new();
            for (x, look) in self.things.iter().zip(&self.looks) {
                let uv = project(&self.k, pose, x).expect("in front of the camera");
                let mut noise = || (0..12).map(|_| (self.random)()).sum::<f64>() - 6.0;
                let mut at = KeyPoint::new(uv.x + sigma * noise(), uv.y + sigma * noise());
                at.size = 31.0 * sigma;
                frame.push(Descriptor::new(look.clone(), at));
            }
            frame
        }

        /// Make a keyframe of it, linked to the points of the map at the start.
        fn keep(&mut self, pose: &Pose, frame: Descriptors, known: usize) {
            let id = self.map.keyframes.len() as u64;
            let c2w = pose.inverse();
            let typed = TypedPose::new(
                Point3::from(c2w.translation.cast::<f32>()),
                c2w.rotation_matrix().cast::<f32>(),
                FrameConvention::opencv(),
            );
            let mut kf = KeyFrame::new(id, typed, KeyPoints { keypoints: vec![] }, frame);
            kf.map_points = vec![None; self.things.len()];
            for (i, link) in kf.map_points.iter_mut().enumerate().take(known) {
                *link = Some(i as u64);
                write_point(&self.map, i).observations.push((id, i));
            }
            self.map.keyframes.push(Arc::new(RwLock::new(kf)));
        }

        /// The median of how many times too far away the new points are, seen from the
        /// origin.
        fn depth_ratio(&self, created: &[usize]) -> f64 {
            let mut ratios: Vec<f64> = created
                .iter()
                .map(|&i| {
                    let p = read_point(&self.map, i);
                    let thing = p.observations[0].1;
                    f64::from(p.world_pos.z) / self.things[thing].z
                })
                .collect();
            ratios.sort_by(f64::total_cmp);
            ratios[ratios.len() / 2]
        }
    }

    fn moved(x: f64) -> Pose {
        Pose::new(Matrix3::identity(), Vector3::new(-x, 0.0, 0.0))
    }

    /// While the camera has hardly moved, noise decides which points seem to have
    /// parallax, and those are too close.
    #[test]
    fn new_points_wait_until_their_depth_is_not_a_matter_of_luck() {
        let known = 40;
        let mut room = Room::new(500, known);
        for x in [0.0, 0.04] {
            let frame = room.see(&moved(x), 2.0);
            room.keep(&moved(x), frame, known);
        }
        let k = room.k;
        let created = triangulate_new_points(&k, &mut room.map, 20);
        assert!(
            created.is_empty() || (room.depth_ratio(&created) - 1.0).abs() < 0.05,
            "{} points at {:.2} times their depth",
            created.len(),
            room.depth_ratio(&created)
        );

        let frame = room.see(&moved(0.2), 2.0);
        room.keep(&moved(0.2), frame, known);
        let created = triangulate_new_points(&k, &mut room.map, 20);
        assert!(created.len() > 100, "{} points", created.len());
        let ratio = room.depth_ratio(&created);
        assert!((ratio - 1.0).abs() < 0.05, "{ratio:.2} times their depth");
        assert_links(&room.map);
    }

    /// All keyframes that show a new point observe it, but not one that has something
    /// else there that looks the same.
    #[test]
    fn a_new_point_is_seen_by_every_keyframe_that_agrees() {
        let known = 20;
        let mut room = Room::new(120, known);
        let k = room.k;
        for i in 0..5 {
            let pose = moved(0.1 * i as f64);
            let mut frame = room.see(&pose, 1.0);
            if i == 2 {
                for d in &mut frame.descriptors[known..] {
                    d.keypoint.x += 15.0;
                }
            }
            room.keep(&pose, frame, known);
        }
        let created = triangulate_new_points(&k, &mut room.map, 20);
        assert!(created.len() > 60, "{} points", created.len());
        let (mut seen, mut wrong) = (0, 0);
        for &i in &created {
            let p = read_point(&room.map, i);
            wrong += usize::from(p.observations.iter().any(|&(kf, _)| kf == 2));
            seen += p.observations.len();
        }
        // Noise makes a few of the right ones disagree.
        assert!(wrong * 20 < created.len(), "{wrong} of {}", created.len());
        assert!(seen as f64 > 3.0 * created.len() as f64, "{seen}");
        assert_links(&room.map);
    }

    /// How many degrees off the pose of a frame is, without and with the features that
    /// have no map point, when the points that are left are in a corner of the image. One
    /// in `wrong` of the other features is something else that looks the same.
    fn turn_error(wrong: usize) -> (f64, f64) {
        let known = 12;
        let mut room = Room::new(300, known);
        let k = room.k;
        for (i, x) in room.things.iter_mut().take(known).enumerate() {
            *x = Vector3::new(-0.45 + 0.02 * (i % 4) as f64, 0.02 * (i / 4) as f64, 1.0) * 3.0;
            write_point(&room.map, i).world_pos = Point3::from(x.cast::<f32>());
        }
        let frame = room.see(&Pose::identity(), 1.0);
        room.keep(&Pose::identity(), frame, known);
        let turn = UnitQuaternion::from_euler_angles(0.01, 0.05, -0.02);
        let truth = Pose::from_quat_translation(turn, Vector3::new(0.03, 0.02, 0.0));
        let start = Pose::from_quat_translation(
            UnitQuaternion::from_euler_angles(0.004, -0.004, 0.004) * turn,
            truth.translation,
        );
        let pairs: Vec<_> = (0..known).map(|i| (i, i)).collect();
        let off = |pose: Pose| (pose.rotation * turn.inverse()).angle().to_degrees();

        let (mut without, mut with) = (0.0, 0.0);
        for _ in 0..8 {
            let mut frame = room.see(&truth, 1.0);
            for i in (known..frame.len()).step_by(wrong) {
                let (sin, cos) = (i as f64).sin_cos();
                frame.descriptors[i].keypoint.x += 12.0 * cos;
                frame.descriptors[i].keypoint.y += 12.0 * sin;
            }
            let seen = sightings(&room.map, &frame, &[], &pairs);
            let mapped: Vec<bool> = (0..frame.len()).map(|i| i < known).collect();
            let rays = unmapped_rays(&k, &room.map, &frame, &mapped, &start, 0);
            assert!(rays.len() > 200, "{} rays", rays.len());
            without += off(refine_pose(&k, &start, None, &seen, 5.0).pose) / 8.0;
            with += off(refine_pose_with_rays(&k, &start, None, &seen, &rays, 5.0).pose) / 8.0;
        }
        (without, with)
    }

    #[test]
    fn features_without_a_point_hold_the_direction_of_the_camera() {
        for wrong in [usize::MAX, 10] {
            let (without, with) = turn_error(wrong);
            assert!(
                with < 0.1 * without,
                "{with:.3} degrees off, {without:.3} without them"
            );
        }
    }

    /// A point seen from almost one place only may be anywhere along the ray, and says
    /// nothing about the way of the camera along it.
    #[test]
    fn a_point_of_unknown_depth_does_not_pull_the_camera() {
        let known = 60;
        let mut room = Room::new(known, known);
        let k = room.k;
        for x in [0.0, 0.01, 0.3] {
            let frame = room.see(&moved(x), 1.0);
            room.keep(&moved(x), frame, known);
        }
        // Half of the points were not seen from the side, and are too close.
        for i in 0..known / 2 {
            let mut p = write_point(&room.map, i);
            p.observations.retain(|&(kf, _)| kf != 2);
            p.world_pos = Point3::from(0.8 * p.world_pos.coords);
        }
        let truth = moved(0.15);
        let frame = room.see(&truth, 1.0);
        let pairs: Vec<_> = (0..known).map(|i| (i, i)).collect();
        let mut seen = sightings(&room.map, &frame, &[], &pairs);
        let off = |seen: &[Sighting]| {
            let pose = refine_pose(&k, &truth, None, seen, 50.0).pose;
            (pose.inverse().translation - truth.inverse().translation).norm()
        };
        let without = off(&seen);
        for (s, &(point, _)) in seen.iter_mut().zip(&pairs) {
            s.spread = point_spread(&k, &room.map, point);
        }
        let with = off(&seen);
        assert!(
            with < 0.01 && with < 0.3 * without,
            "{with:.4} m off, {without:.4} m if the points count as known"
        );
    }

    /// A wall is 4 m away, and the features on it are in a small part of the image. A step
    /// to the side and a turn are then almost the same, unless the motion so far counts.
    #[test]
    fn the_motion_so_far_holds_the_camera_before_a_wall_far_away() {
        let known = 30;
        let mut room = Room::new(known, known);
        let k = room.k;
        for (i, x) in room.things.iter_mut().enumerate() {
            *x = Vector3::new(0.1 * (i % 6) as f64, 0.1 * (i / 6) as f64, 4.0);
            write_point(&room.map, i).world_pos = Point3::from(x.cast::<f32>());
        }
        let pairs: Vec<_> = (0..known).map(|i| (i, i)).collect();
        let truth = moved(0.1);
        let place = |pose: &Pose| pose.inverse().translation;
        let expected = Expected::with_sigmas(moved(0.103), 0.006, 0.005);
        let (mut without, mut with) = (0.0, 0.0);
        for _ in 0..16 {
            let frame = room.see(&truth, 1.0);
            let seen = sightings(&room.map, &frame, &[], &pairs);
            let off = |expected: Option<&Expected>| {
                let pose = refine_pose(&k, &truth, expected, &seen, 5.0).pose;
                (place(&pose) - place(&truth)).norm() / 16.0
            };
            without += off(None);
            with += off(Some(&expected));
        }
        assert!(without > 0.05, "{without:.4} m off without");
        assert!(with < 0.006, "{with:.4} m off, {without:.4} without");
    }

    /// The camera was bumped, 60 standard deviations away from where it was expected.
    #[test]
    fn a_surprise_does_not_hold_a_camera_that_sees_enough() {
        let known = 200;
        let mut room = Room::new(known, known);
        let truth = moved(0.1);
        let frame = room.see(&truth, 1.0);
        let pairs: Vec<_> = (0..known).map(|i| (i, i)).collect();
        let seen = sightings(&room.map, &frame, &[], &pairs);
        let expected = Expected::with_sigmas(moved(0.4), 0.006, 0.005);
        let off = |expected: Option<&Expected>| {
            let pose = refine_pose(&room.k, &truth, expected, &seen, 5.0).pose;
            (pose.inverse().translation - truth.inverse().translation).norm()
        };
        let (without, with) = (off(None), off(Some(&expected)));
        assert!(without < 0.005, "{without:.4} m off without");
        assert!(with < 0.01, "{with:.4} m off, {without:.4} without");
    }

    /// Exact sightings are worth the square of the threshold each. A pose that is expected
    /// 2 standard deviations away costs 4, and one 13 away `3 * (2 * 13 - 3)`.
    #[test]
    fn the_score_is_what_the_sightings_say_less_the_surprise() {
        let known = 200;
        let mut room = Room::new(known, known);
        let frame = room.see(&moved(0.1), 0.0);
        let pairs: Vec<_> = (0..known).map(|i| (i, i)).collect();
        let seen = sightings(&room.map, &frame, &[], &pairs);
        let score = |expected: Option<&Expected>| {
            refine_pose(&room.k, &moved(0.1), expected, &seen, 5.0).score
        };
        let at = |x: f64, y: f64| {
            Expected::with_sigmas(
                Pose::from_quat_translation(UnitQuaternion::identity(), Vector3::new(-x, y, 0.0)),
                1.0,
                1e3,
            )
        };
        let most = 25.0 * known as f64;
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3, "{a} and not {b}");
        near(score(None), most);
        near(score(Some(&at(0.1 + 1200.0, 1600.0))), most - 4.0);
        near(score(Some(&at(0.1 + 5e3, 12e3))), most - 69.0);
    }

    /// The camera is held where it is. A depth 2 standard deviations off costs 4, one that
    /// is 10 off no more than 25, and a feature 3 off in the image 9.
    #[test]
    fn a_wrong_depth_lowers_the_score_up_to_a_limit() {
        let known = 200;
        let mut room = Room::new(known, known);
        let truth = moved(0.1);
        let frame = room.see(&truth, 0.0);
        let pairs: Vec<_> = (0..known).map(|i| (i, i)).collect();
        let mut seen = sightings(&room.map, &frame, &[], &pairs);
        for (sighting, errors) in seen.iter_mut().zip([2.0, 10.0, 10.0]) {
            let z = (truth.rotation * sighting.point + truth.translation).z + 0.5;
            sighting.depth = Some(FeatureDepth {
                z: z as f32,
                weight: (errors * z / (0.5 * room.k.fx)) as f32,
            });
        }
        seen[2].uv.y += 3.0 * seen[2].sigma;
        let held = Expected::with_sigmas(truth, 1e-9, 1e-9);
        let refined = refine_pose(&room.k, &truth, Some(&held), &seen, 5.0);
        let score = 25.0 * known as f64 - 4.0 - 25.0 - (25.0 + 9.0);
        assert!((refined.score - score).abs() < 1e-2, "{}", refined.score);
    }

    /// Beside the expected pose, for the way that [`refine_pose`] moves a pose.
    #[test]
    fn the_gradient_of_the_surprise_matches_finite_differences() {
        let turned = |w: [f64; 3], t: [f64; 3]| {
            Pose::from_quat_translation(
                UnitQuaternion::from_scaled_axis(Vector3::from(w)),
                Vector3::from(t),
            )
        };
        let expected =
            Expected::with_sigmas(turned([0.3, -0.5, 0.2], [1.0, 2.0, -0.5]), 0.02, 0.01);
        let pose = turned([0.3, -0.5, 0.2], [1.02, 1.97, -0.51]);
        let (_, j) = expected.residual(&pose);
        for i in 0..6 {
            let at = |h: f64| {
                let mut step = Vector6::zeros();
                step[i] = h;
                let turn = UnitQuaternion::from_scaled_axis(step.fixed_rows::<3>(0).into_owned());
                let next = Pose::from_quat_translation(
                    turn * pose.rotation,
                    pose.translation + step.fixed_rows::<3>(3),
                );
                expected.residual(&next).0
            };
            let numeric = (at(1e-6) - at(-1e-6)) / 2e-6;
            let off = (numeric - j.column(i)).norm();
            assert!(off < 1e-5 * j.norm(), "{i}: {off} off");
        }
    }

    /// A feature that is where the frame sees the thing has no residual, and beside it
    /// the gradients are those of finite differences: next to the epipolar line, beyond
    /// infinity, and closer than anything can be.
    #[test]
    fn the_gradients_of_a_ray_match_finite_differences() {
        let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let pose = |r: [f64; 3], t: [f64; 3]| {
            Pose::from_quat_translation(
                UnitQuaternion::from_euler_angles(r[0], r[1], r[2]),
                Vector3::from(t),
            )
        };
        let from = pose([0.1, -0.2, 0.05], [0.2, 0.1, -0.3]);
        let at = pose([0.12, -0.1, 0.02], [0.05, 0.12, -0.2]);
        let old = Vector3::new(0.3, -0.2, 1.0);
        let seen = |inverse_depth: f64| {
            let across = at.rotation * from.rotation.inverse();
            let t = at.translation - across * from.translation;
            let c = across * old + inverse_depth * t;
            c / c.z
        };
        let ray = |new| Ray {
            from,
            old,
            new,
            sigma: 1.5,
            nearest: 0.5,
            weight: 1.0,
        };
        for inverse_depth in [0.0, 0.5, 2.0] {
            assert!(ray(seen(inverse_depth)).error(&k, &at) < 1e-9);
        }

        for inverse_depth in [0.5, -1.0, 3.0] {
            let ray = ray(seen(inverse_depth) + Vector3::new(1.0, -2.0, 0.0) / 500.0);
            let half = |pose: &Pose| 0.5 * ray.error(&k, pose).powi(2);
            assert!(half(&at) > 0.1);
            let [a, b] = ray.residuals(&k, &at).unwrap();
            let gradient = a.0 * a.1 + b.0 * b.1;
            for i in 0..6 {
                let moved = |by: f64| {
                    let mut d = Vector6::zeros();
                    d[i] = by;
                    let turn = UnitQuaternion::from_scaled_axis(d.fixed_rows::<3>(0).into_owned());
                    Pose::from_quat_translation(
                        turn * at.rotation,
                        at.translation + d.fixed_rows::<3>(3),
                    )
                };
                let numeric = (half(&moved(1e-6)) - half(&moved(-1e-6))) / 2e-6;
                assert!(
                    (numeric - gradient[i]).abs() < 1e-4 * gradient.norm(),
                    "{inverse_depth} {i}: {numeric} but {}",
                    gradient[i]
                );
            }
        }
    }
}
