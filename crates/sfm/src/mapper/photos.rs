//! Mapping with cameras that nobody calibrated, or that differ from view to view.
//!
//! The mapper itself works with one ideal camera. So the features of all photos are first
//! moved to where such a camera would see them. The map then tells the true cameras better,
//! which moves the features, and so on, until nothing changes any more.

use super::*;
use cv_calib3d::{UsacOptions, find_fundamental_mat_usac};
use cv_core::{Distortion, Error, LensModel, PinholeModel, Result};

/// What [`map_photos`] may change of the cameras it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraRefinement {
    /// Nothing: all are calibrated.
    None,
    /// The focal length.
    Focal,
    /// The focal length and the radial distortion `k1` and `k2`.
    #[default]
    FocalAndRadial,
}

/// Settings of [`map_photos`].
#[derive(Debug, Clone)]
pub struct PhotoConfig {
    /// Settings of the mapper. Its distances are in pixels of the ideal camera, which
    /// are about as large as those of the photos.
    pub mapper: MapperConfig,
    /// What to change of the cameras.
    pub refine: CameraRefinement,
    /// How many times at most to map with better cameras.
    pub max_rounds: usize,
}

impl Default for PhotoConfig {
    /// For SIFT features of photos in any order.
    fn default() -> Self {
        Self {
            mapper: MapperConfig {
                pair_selection: PairSelection::Exhaustive,
                ..MapperConfig::for_sift()
            },
            refine: CameraRefinement::default(),
            max_rounds: 4,
        }
    }
}

/// What [`map_photos`] found.
#[derive(Debug, Clone)]
pub struct PhotoMapping {
    /// The maps. Their observations name the features of the photos as they were given.
    pub mapping: Mapping,
    /// The cameras, in the order of the guesses. One that no view of the map was taken
    /// with is as it was guessed.
    pub cameras: Vec<PinholeModel>,
    /// How many times the views were mapped.
    pub rounds: usize,
    /// Whether the last round left the cameras as they were, to within two pixels.
    pub converged: bool,
}

/// Map photos of cameras that may differ, and need not be calibrated.
///
/// `camera_of` tells for each view which of the `cameras` it was taken with. `None` stands
/// for a camera of which nothing is known. Its focal length then follows from the matches
/// between the photos, its principal point is the middle of the image. Photos of one phone
/// or camera should share an entry, unless the zoom changed: the fewer cameras there are,
/// the better each is determined.
///
/// The keypoints are those of the photos, with the distortion of the lens.
///
/// A focal length can only be found if the views turn towards each other. Photos from a
/// camera that moves along without turning, or of a single flat wall, fit many.
///
/// # Errors
/// `InvalidInput` if `camera_of` has another length than `views` or names a camera that is
/// not there, for a camera without a positive focal length, for views of an unknown camera
/// that differ in size, and if a camera to be refined has a distortion other than `k1` and
/// `k2`.
pub fn map_photos(
    views: &[View],
    camera_of: &[usize],
    cameras: &[Option<PinholeModel>],
    config: &PhotoConfig,
) -> Result<PhotoMapping> {
    let (mut cameras, unknown) = first_cameras(views, camera_of, cameras, config)?;
    // Better cameras move the features, but do not change what they look like.
    let matches: Matches = select_pairs(views, &config.mapper)
        .into_par_iter()
        .map(|(a, b)| {
            let matches = descriptor_matches(&views[a], &views[b], &config.mapper);
            ((a, b), matches)
        })
        .collect();
    if !unknown.is_empty() {
        guess_focals(
            views,
            camera_of,
            &mut cameras,
            &unknown,
            &matches,
            &config.mapper,
        );
    }
    let mut rounds = 0;
    loop {
        rounds += 1;
        let (seen, ideal) = as_seen_by_one(views, camera_of, &cameras);
        let mut mapping = map_matched_views(&seen, &ideal, &config.mapper, Some(&matches));
        let mut converged = config.refine == CameraRefinement::None;
        let mut better = None;
        if !converged {
            better = refine_cameras(&mut mapping, views, camera_of, &cameras, config);
        }
        if let Some(better) = better {
            let moved = (cameras.iter().zip(&better))
                .map(|(old, new)| displacement(old, new))
                .fold(0.0, f64::max);
            for camera in &better {
                progress(format_args!(
                    "round {rounds}, moved {moved:.2} px: {camera:?}"
                ));
            }
            converged = moved <= SAME_CAMERA_PX;
            cameras = better;
            if !converged && rounds < config.max_rounds {
                continue;
            }
        }
        return Ok(PhotoMapping {
            mapping,
            cameras,
            rounds,
            converged,
        });
    }
}

/// Two cameras that see every pixel in directions this close together are the same. The
/// last adjustment leaves less than that between the cameras and the map.
const SAME_CAMERA_PX: f64 = 2.0;

/// The usual focal length, in units of the longer side of an image.
const USUAL_FOCAL: f64 = 1.2;

/// The focal lengths that a camera can have, in the same units.
const FOCAL_RANGE: std::ops::Range<f64> = 0.2..10.0;

fn is_focal(camera: &PinholeModel) -> bool {
    let k = &camera.intrinsics;
    let side = f64::from(k.width.max(k.height).max(1));
    FOCAL_RANGE.contains(&(k.fx / side)) && FOCAL_RANGE.contains(&(k.fy / side))
}

/// The cameras as they are given, with the usual focal length for those that are not. The
/// numbers of these are returned as well.
fn first_cameras(
    views: &[View],
    camera_of: &[usize],
    given: &[Option<PinholeModel>],
    config: &PhotoConfig,
) -> Result<(Vec<PinholeModel>, Vec<usize>)> {
    let fail = |what: String| Err(Error::InvalidInput(format!("map_photos: {what}")));
    if camera_of.len() != views.len() {
        return fail(format!(
            "{} views, but the cameras of {}",
            views.len(),
            camera_of.len()
        ));
    }
    if let Some(&camera) = camera_of.iter().find(|&&c| c >= given.len()) {
        return fail(format!("no camera {camera}, there are {}", given.len()));
    }
    let mut cameras = Vec::with_capacity(given.len());
    for (i, camera) in given.iter().enumerate() {
        if let Some(PinholeModel {
            intrinsics: k,
            distortion: d,
        }) = camera
        {
            let numbers = [k.fx, k.fy, k.cx, k.cy, d.k1, d.k2, d.k3, d.p1, d.p2];
            if !(numbers.iter().all(|v| v.is_finite()) && k.fx > 0.0 && k.fy > 0.0) {
                return fail(format!("camera {i} is {camera:?}"));
            }
            if config.refine != CameraRefinement::None && [d.k3, d.p1, d.p2] != [0.0; 3] {
                return fail(format!(
                    "camera {i} has a distortion other than k1 and k2, which cannot be refined"
                ));
            }
            cameras.push(PinholeModel::new(*k, *d));
            continue;
        }
        let mut sizes = (views.iter().zip(camera_of))
            .filter(|&(_, &c)| c == i)
            .map(|(view, _)| (view.width, view.height));
        let (width, height) = sizes.next().unwrap_or((1, 1));
        if let Some(other) = sizes.find(|&size| size != (width, height)) {
            return fail(format!(
                "camera {i} has images of {width}x{height} and {}x{} pixels",
                other.0, other.1
            ));
        }
        let focal = USUAL_FOCAL * f64::from(width.max(height).max(1));
        let center = |side: u32| 0.5 * (f64::from(side) - 1.0);
        cameras.push(PinholeModel::new(
            CameraIntrinsics::new(focal, focal, center(width), center(height), width, height),
            Distortion::none(),
        ));
    }
    let unknown = (0..given.len()).filter(|&i| given[i].is_none()).collect();
    Ok((cameras, unknown))
}

/// Pairs of views that take part in the first guess of the focal lengths, at most.
const GUESS_PAIRS: usize = 400;

/// Find the focal lengths of the `unknown` cameras that fit the epipolar geometry of the
/// pairs of views best.
///
/// The two largest singular values of an essential matrix are equal, and a wrong focal
/// length makes them differ. One pair tells little: many motions leave the focal length
/// open, and noise does the rest. All pairs together do.
fn guess_focals(
    views: &[View],
    camera_of: &[usize],
    cameras: &mut [PinholeModel],
    unknown: &[usize],
    matches: &Matches,
    config: &MapperConfig,
) {
    let least = config.min_pair_matches.max(8);
    let all: Vec<_> = (matches.iter())
        .filter(|(_, matches)| matches.len() >= least)
        .collect();
    let step = all.len().div_ceil(GUESS_PAIRS).max(1);
    let some: Vec<_> = all.into_iter().step_by(step).collect();
    // In coordinates whose origin is the principal point, without a known distortion.
    let place = |view: usize, keypoint: usize| -> Option<Point2<f64>> {
        let camera = &cameras[camera_of[view]];
        let k = &camera.intrinsics;
        let at = views[view].keypoints.get(keypoint)?;
        let (x, y) =
            (camera.distortion).remove_checked((at.x - k.cx) / k.fx, (at.y - k.cy) / k.fy)?;
        let focal = 0.5 * (k.fx + k.fy);
        Some(Point2::new(x * focal, y * focal))
    };
    let geometry: Vec<(usize, usize, Matrix3<f64>, f64)> = some
        .par_iter()
        .filter_map(|&&((a, b), ref matches)| {
            let (first, second): (Vec<_>, Vec<_>) = (matches.iter())
                .filter_map(|&(i, j)| Some((place(a, i)?, place(b, j)?)))
                .unzip();
            if first.len() < least {
                return None;
            }
            let options = UsacOptions {
                seed: pair_seed(a, b),
                ..UsacOptions::new(config.f_ransac_threshold_px)
            };
            let fit = find_fundamental_mat_usac(&first, &second, &options).ok()?;
            (fit.inliers >= config.min_pair_inliers.max(8))
                .then(|| (camera_of[a], camera_of[b], fit.model, fit.inliers as f64))
        })
        .collect();

    let scale = |focal: f64| Matrix3::from_diagonal(&Vector3::new(focal, focal, 1.0));
    // How unlike an essential matrix all pairs are that `takes_part` chooses.
    let cost = |focals: &[f64], takes_part: &dyn Fn(usize) -> bool| -> f64 {
        let (mut sum, mut weights) = (0.0, 1e-9);
        for (a, b, fundamental, inliers) in &geometry {
            if !(takes_part(*a) || takes_part(*b)) {
                continue;
            }
            let essential = scale(focals[*b]) * fundamental * scale(focals[*a]);
            let mut s = essential.singular_values();
            s.as_mut_slice().sort_by(|x, y| y.total_cmp(x));
            let weight = inliers.sqrt();
            sum += weight * (1.0 - s[1] / s[0].max(1e-300)).min(MOST_UNLIKE);
            weights += weight;
        }
        sum / weights
    };
    let side = |camera: &PinholeModel| {
        f64::from(camera.intrinsics.width.max(camera.intrinsics.height).max(1))
    };
    // From 0.4 to 4 times the longer side, in steps of 4 %.
    let choices: Vec<f64> = (0..=60)
        .map(|i| 0.4 * (f64::from(i) * 10f64.ln() / 60.0).exp())
        .collect();
    let best = |cost: &dyn Fn(f64) -> f64| -> f64 {
        choices
            .iter()
            // Where the pairs do not tell, the usual one.
            .map(|&c| (cost(c) + 1e-3 * (c / USUAL_FOCAL).ln().powi(2), c))
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .map_or(USUAL_FOCAL, |(_, c)| c)
    };
    let mut focals: Vec<f64> = (cameras.iter())
        .map(|c| 0.5 * (c.intrinsics.fx + c.intrinsics.fy))
        .collect();
    let with = |focals: &[f64], which: &[usize], c: f64| -> Vec<f64> {
        let mut focals = focals.to_vec();
        for &camera in which {
            focals[camera] = c * side(&cameras[camera]);
        }
        focals
    };
    // All together first, then each by itself with what the others have become.
    let c = best(&|c| cost(&with(&focals, unknown, c), &|_| true));
    focals = with(&focals, unknown, c);
    if unknown.len() > 1 {
        for _ in 0..3 {
            for &camera in unknown {
                let c = best(&|c| cost(&with(&focals, &[camera], c), &|i| i == camera));
                focals = with(&focals, &[camera], c);
            }
        }
    }
    progress(format_args!(
        "focal lengths from {} pairs: {focals:?}",
        geometry.len()
    ));
    for &camera in unknown {
        cameras[camera].intrinsics.fx = focals[camera];
        cameras[camera].intrinsics.fy = focals[camera];
    }
}

/// A pair whose singular values differ by more than this share has a wrong geometry.
const MOST_UNLIKE: f64 = 0.3;

/// The views as one ideal camera would have taken them, and that camera.
fn as_seen_by_one(
    views: &[View],
    camera_of: &[usize],
    cameras: &[PinholeModel],
) -> (Vec<View>, CameraIntrinsics) {
    let mut focals: Vec<f64> = camera_of
        .iter()
        .map(|&c| 0.5 * (cameras[c].intrinsics.fx + cameras[c].intrinsics.fy))
        .collect();
    focals.sort_by(f64::total_cmp);
    let focal = focals.get(focals.len() / 2).copied().unwrap_or(1.0);
    let mut seen: Vec<View> = views.to_vec();
    let mut widest = Vector3::new(1.0f64, 1.0, 0.0);
    for (view, &c) in seen.iter_mut().zip(camera_of) {
        let PinholeModel {
            intrinsics: k,
            distortion,
        } = &cameras[c];
        for at in &mut view.keypoints {
            // Where the lens has no inverse there is no such feature. The mapper leaves
            // it out for not being a number.
            let (x, y) = distortion
                .remove_checked((at.x - k.cx) / k.fx, (at.y - k.cy) / k.fy)
                .unwrap_or((f64::NAN, f64::NAN));
            (at.x, at.y) = (x * focal, y * focal);
            // `max` ignores what is not a number.
            widest.x = widest.x.max(at.x.abs());
            widest.y = widest.y.max(at.y.abs());
        }
    }
    let half = |extent: f64| extent.min(WIDEST_TANGENT * focal).ceil() + 1.0;
    let (cx, cy) = (half(widest.x), half(widest.y));
    let (width, height) = ((2.0 * cx) as u32, (2.0 * cy) as u32);
    for view in &mut seen {
        for at in &mut view.keypoints {
            at.x += cx;
            at.y += cy;
        }
        (view.width, view.height) = (width, height);
    }
    let ideal = CameraIntrinsics::new(focal, focal, cx, cy, width, height);
    (seen, ideal)
}

/// Tangent of the largest angle from the axis at which the ideal image ends.
const WIDEST_TANGENT: f64 = 4.0;

/// How far the direction of a pixel moves from one camera to the other, in pixels, at
/// most. Looks at the middle and the outer part of the image.
fn displacement(old: &PinholeModel, new: &PinholeModel) -> f64 {
    let k = &old.intrinsics;
    let (width, height) = (f64::from(k.width), f64::from(k.height));
    let direction = |camera: &PinholeModel, x: f64, y: f64| {
        let k = &camera.intrinsics;
        camera
            .distortion
            .remove_checked((x - k.cx) / k.fx, (y - k.cy) / k.fy)
    };
    let mut most = 0.0f64;
    for (u, v) in (0..=4).flat_map(|i| (0..=4).map(move |j| (i, j))) {
        let (x, y) = (f64::from(u) * 0.25 * width, f64::from(v) * 0.25 * height);
        most = most.max(match (direction(old, x, y), direction(new, x, y)) {
            (Some(a), Some(b)) => (a.0 - b.0).hypot(a.1 - b.1) * new.intrinsics.fx,
            (None, None) => 0.0,
            _ => f64::INFINITY,
        });
    }
    most
}

/// Adjust all maps to the photos themselves, and with the first also the cameras.
///
/// Returns the new cameras. `None`, with the maps as they were, if none could be found.
fn refine_cameras(
    mapping: &mut Mapping,
    views: &[View],
    camera_of: &[usize],
    cameras: &[PinholeModel],
    config: &PhotoConfig,
) -> Option<Vec<PinholeModel>> {
    let mut cameras = cameras.to_vec();
    let photos = Photos {
        views,
        camera_of,
        config: &config.mapper,
    };
    let refine = match config.refine {
        CameraRefinement::None => IntrinsicsRefinement::None,
        CameraRefinement::Focal => IntrinsicsRefinement::Focal,
        CameraRefinement::FocalAndRadial => IntrinsicsRefinement::FocalAndRadial,
    };
    let mut best = mapping.reconstruction.clone();
    for _ in 0..REFINEMENTS {
        cameras = photos.adjust(&mut best, &cameras, refine)?;
    }
    mapping.reconstruction = best;
    for other in &mut mapping.others {
        for _ in 0..REFINEMENTS {
            photos.adjust(other, &cameras, IntrinsicsRefinement::None);
        }
    }
    let map = &mapping.reconstruction;
    let report = &mut mapping.report;
    report.num_points = map.points.len();
    report.num_observations = map.observation_count();
    report.mean_track_length = report.num_observations as f64 / (report.num_points as f64).max(1.0);
    Some(cameras)
}

/// How often to adjust, each time without the observations that did not fit before.
const REFINEMENTS: usize = 3;

struct Photos<'a> {
    views: &'a [View],
    camera_of: &'a [usize],
    config: &'a MapperConfig,
}

impl Photos<'_> {
    /// Adjust a map to the pixels of the photos, then drop the observations that are too
    /// far off, and the points that fewer than two are left of.
    fn adjust(
        &self,
        map: &mut Reconstruction,
        cameras: &[PinholeModel],
        refine: IntrinsicsRefinement,
    ) -> Option<Vec<PinholeModel>> {
        let first = cameras.first()?;
        if map.cameras.len() < 2 || map.points.is_empty() {
            return None;
        }
        let mut problem = BundleProblem::new(first.intrinsics);
        problem.intrinsics = cameras.iter().map(|c| c.intrinsics).collect();
        problem.radial = (cameras.iter())
            .map(|c| [c.distortion.k1, c.distortion.k2])
            .collect();
        let mut slot = vec![usize::MAX; self.views.len()];
        for (i, &(view, pose)) in map.cameras.iter().enumerate() {
            slot[view] = problem.add_camera(pose, i == 0);
            problem.cameras[slot[view]].intrinsics = self.camera_of[view];
        }
        for (point, seen) in map.points.iter().zip(&map.observations) {
            let point = problem.add_point(*point);
            let weight = if seen.len() < 3 { TWO_VIEW_WEIGHT } else { 1.0 };
            for &(view, keypoint) in seen {
                let pixel = self.views[view].keypoints[keypoint].pt();
                problem.add_observation(slot[view], point, pixel);
                if let Some(added) = problem.observations.last_mut() {
                    added.weight = weight;
                }
            }
        }
        let options = BundleOptions {
            max_iterations: 50,
            kernel: RobustKernel::Huber(HUBER_PX),
            refine_intrinsics: refine,
            ..BundleOptions::default()
        };
        problem.solve(&options).ok()?;

        let adjusted: Vec<PinholeModel> = (problem.intrinsics.iter().zip(&problem.radial))
            .map(|(k, r)| PinholeModel::new(*k, Distortion::new(r[0], r[1], 0.0, 0.0, 0.0)))
            .collect();
        // How far from the axis each camera sees a point, where its lens is known.
        let mut reach = vec![0.0f64; cameras.len()];
        for o in &problem.observations {
            let camera = &problem.cameras[o.camera];
            let at = camera.pose.transform_point(&problem.points[o.point]);
            if at.z > 0.0 {
                let r = at.x.hypot(at.y) / at.z;
                reach[camera.intrinsics] = reach[camera.intrinsics].max(r.min(WIDEST_TANGENT));
            }
        }
        let sound = |(camera, &reach): (&PinholeModel, &f64)| {
            is_focal(camera) && camera.distortion.rises_within(reach, LEAST_SLOPE)
        };
        if refine != IntrinsicsRefinement::None && !adjusted.iter().zip(&reach).all(sound) {
            return None;
        }
        if !problem.cameras.iter().all(|c| pose_is_finite(&c.pose))
            || !problem.points.iter().all(point_is_finite)
        {
            return None;
        }

        for ((_, pose), camera) in map.cameras.iter_mut().zip(&problem.cameras) {
            *pose = camera.pose;
        }
        let errors = problem.reprojection_errors();
        let mut at = 0;
        let (mut points, mut observations) = (Vec::new(), Vec::new());
        for (point, seen) in problem.points.iter().zip(&map.observations) {
            let errors = &errors[at..at + seen.len()];
            at += seen.len();
            let kept: Vec<(usize, usize)> = (seen.iter().zip(errors))
                .filter(|&(_, &error)| error <= self.config.max_reproj_px)
                .map(|(&seen, _)| seen)
                .collect();
            if kept.len() >= 2 {
                points.push(*point);
                observations.push(kept);
            }
        }
        (map.points, map.observations) = (points, observations);
        Some(adjusted)
    }
}

/// A lens has to keep at least this share of its magnification as far out as it is used.
const LEAST_SLOPE: f64 = 0.1;
