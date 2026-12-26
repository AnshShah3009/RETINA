use crate::calibration::{
    CameraCalibrationResult, ExtendedCalibrationOptions, FisheyeCalibrationOptions, MAX_ITERATIONS,
    board_poses, calibrate_camera_extended, calibrate_camera_fisheye, fisheye_fixed_parameters,
};
use crate::calibration_solver::{self, AnyEye, Fixed, Loss, Optics, Rig, Sight};
use crate::new_camera::require_camera;
use crate::{Lens, Result};
use cv_core::{CameraIntrinsics, Error, LensModel, Pose};
use nalgebra::{Matrix2, Matrix6, Point2, Point3, Vector2};
use rayon::prelude::*;

/// What is known of a camera before [`calibrate_cameras`].
#[derive(Debug, Clone, Copy)]
pub enum RigCamera {
    /// Nothing but the size of its images: a camera with
    /// [`ExtendedDistortion`](cv_core::ExtendedDistortion), by default its
    /// first five coefficients.
    Perspective {
        image_size: (u32, u32),
        options: ExtendedCalibrationOptions,
    },
    /// Nothing but the size of its images: a camera with
    /// [`FisheyeDistortion`](cv_core::FisheyeDistortion).
    Fisheye {
        image_size: (u32, u32),
        options: FisheyeCalibrationOptions,
    },
    /// Calibrated before. It stays as it is, or with `refine` it is improved
    /// too, where a coefficient of the lens that is zero stays zero.
    Known {
        intrinsics: CameraIntrinsics,
        lens: Lens,
        refine: bool,
    },
}

/// Cameras that are fixed to each other, found by [`calibrate_cameras`].
#[derive(Debug, Clone)]
pub struct RigCalibration {
    pub cameras: Vec<CalibratedCamera>,
    /// From the board of every view to the first camera, whether that camera
    /// saw it or not. `None` where no camera saw enough of the board to place
    /// it; such a view was not used.
    pub board_poses: Vec<Option<Pose>>,
    /// Root mean square error of every camera, then view, in pixels. `None`
    /// where the camera did not see the board or the view was not used. One
    /// that is far above the others points to a wrongly detected board.
    pub view_errors: Vec<Vec<Option<f64>>>,
    /// Over all points of all cameras, in pixels.
    pub rms_reprojection_error: f64,
}

/// One camera of a [`RigCalibration`].
#[derive(Debug, Clone)]
pub struct CalibratedCamera {
    pub intrinsics: CameraIntrinsics,
    pub lens: Lens,
    /// From the first camera's frame to this one's.
    pub pose: Pose,
    /// Over the points that this camera saw, in pixels.
    pub rms_reprojection_error: f64,
    pub uncertainty: CameraUncertainty,
}

/// How far the parameters of a camera may be off, to first order, if the errors
/// of the pixels are independent and as large as those that were left.
///
/// Infinite where the views do not determine a parameter, whose covariances
/// with others are then given as zero, and zero for one that was fixed.
#[derive(Debug, Clone)]
pub struct CameraUncertainty {
    /// Standard deviations of `fx`, `fy`, `cx` and `cy`, in pixels.
    pub intrinsics: [f64; 4],
    /// Standard deviations of the coefficients of the lens, in OpenCV's order.
    pub lens: Vec<f64>,
    /// Covariance of the pose, first by a rotation vector in radians, then by
    /// the translation. The rotation is about the axes of this camera: it turns
    /// a pose `R` into `exp(w) R`.
    pub pose: Matrix6<f64>,
}

/// Calibrates any number of cameras that are fixed to each other, from views
/// of a flat board, `cv2.calibrateMultiview`.
///
/// Not every camera has to see every board. It is enough that some views link
/// any two cameras, if need be through others in between. Perspective and
/// fisheye cameras can be mixed.
///
/// - `object_points[view]` are the points of the board, with `z = 0`.
/// - `image_points[camera][view]` are the pixels at which a camera saw them, in
///   the same order. It is empty if the camera did not see the board in that
///   view, and a point that it did not see is NaN.
/// - `cameras` says what is known of each camera.
/// - `outlier_scale` makes the fit robust: an error of so many pixels counts
///   half, a larger one less. A few times the error of a good corner is a good
///   choice. Without it all points count the same.
///
/// Each camera is first calibrated alone, unless it is known, and chains of
/// cameras that saw the same boards give the first poses. Then the poses, the
/// boards and all cameras are fitted to all points at once. OpenCV keeps the
/// cameras in this last step as they were calibrated alone.
///
/// ```
/// use cv_calib3d::{
///     Lens, RigCamera, calibrate_cameras, generate_chessboard_object_points,
///     project_points_with_distortion,
/// };
/// use cv_core::{CameraIntrinsics, Distortion, Pose};
/// use nalgebra::{Rotation3, Vector3};
///
/// let k = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
/// let lens = Distortion::none();
/// let pose = |turn: f64, x: f64, z: f64| {
///     let rotation = Rotation3::from_scaled_axis(Vector3::new(0.1, turn, 0.0)).into_inner();
///     Pose::new(rotation, Vector3::new(x, -0.1, z))
/// };
/// // Three cameras side by side. The outer ones never see the same board.
/// let rig = [pose(0.0, 0.0, 0.0), pose(0.3, -0.3, 0.0), pose(0.6, -0.6, 0.1)];
/// let rig = rig.map(|camera| camera.compose(&rig[0].inverse()));
/// let boards = [pose(0.3, -0.1, 0.8), pose(-0.4, 0.2, 0.9)];
/// let seen_by = [[true, true, false], [false, true, true]];
///
/// let board = generate_chessboard_object_points((7, 5), 0.04);
/// let images: Vec<Vec<_>> = (0..3)
///     .map(|camera| {
///         let see = |view: usize| match seen_by[view][camera] {
///             true => {
///                 let pose = rig[camera].compose(&boards[view]);
///                 project_points_with_distortion(&board, &k, &pose, &lens).unwrap()
///             }
///             false => Vec::new(),
///         };
///         (0..2).map(see).collect()
///     })
///     .collect();
///
/// let known = RigCamera::Known { intrinsics: k, lens: Lens::from(lens), refine: false };
/// let found = calibrate_cameras(&vec![board; 2], &images, &[known; 3], None).unwrap();
/// let error = found.cameras[2].pose.translation - rig[2].translation;
/// assert!(error.norm() < 1e-6);
/// assert!(found.view_errors[2][0].is_none());
/// ```
///
/// # Errors
/// - Numbers of cameras, views or points that do not match, points of the board
///   that are not finite or have `z != 0`, a known camera whose parameters are
///   not finite or whose focal length is zero, or an `outlier_scale` that is
///   not positive.
/// - A camera that is not known, or that is to be refined, with fewer than
///   three views in which it can place the board: that takes four points, and
///   more than one of them off any line. One such view is enough for a
///   perspective camera with
///   [`initial`](ExtendedCalibrationOptions::initial).
/// - No view in which a camera can place the board.
/// - Cameras that no chain of common views links to the first one.
pub fn calibrate_cameras(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Vec<Point2<f64>>>],
    cameras: &[RigCamera],
    outlier_scale: Option<f64>,
) -> Result<RigCalibration> {
    check(object_points, image_points, cameras, outlier_scale)?;
    let loss = outlier_scale.map_or(Loss::Squares, Loss::Cauchy);
    let seen: Vec<Vec<Seen>> = image_points
        .iter()
        .map(|images| {
            let views = object_points.iter().zip(images);
            views
                .map(|(board, image)| Seen::new(board, image))
                .collect()
        })
        .collect();

    let alone = (cameras.par_iter().zip(&seen).enumerate())
        .map(|(i, (camera, seen))| calibrate_alone(i, camera, seen))
        .collect::<Vec<_>>()
        // The error of the first camera, not of the fastest thread.
        .into_iter()
        .collect::<Result<Vec<Alone>>>()?;
    let poses = chain(&alone, &seen)?;
    let boards: Vec<Option<Pose>> = (0..object_points.len())
        .into_par_iter()
        .map(|view| place_board(&alone, &poses, &seen, view))
        .collect();
    if boards.iter().all(Option::is_none) {
        return Err(Error::InvalidInput(
            "calibrate_cameras: no camera saw enough of any board to place it".into(),
        ));
    }

    let sights: Vec<Vec<Sight>> = (0..object_points.len())
        .filter(|&view| boards[view].is_some())
        .map(|view| {
            let sights = seen.iter().enumerate();
            let sights = sights.map(|(camera, seen)| seen[view].sight(camera));
            sights.filter(|sight| !sight.object.is_empty()).collect()
        })
        .collect();
    let start = Rig {
        cameras: alone.iter().map(|camera| camera.eye).collect(),
        poses,
        boards: boards.iter().copied().flatten().collect(),
    };
    let fixed: Vec<Fixed> = alone.iter().map(|camera| camera.fixed).collect();
    let rig = calibration_solver::minimize(start, &sights, &fixed, loss, MAX_ITERATIONS);
    let spread = calibration_solver::spread(&rig, &sights, &fixed, loss);

    let mut fitted = rig.boards.iter();
    let board_poses: Vec<Option<Pose>> = boards
        .iter()
        .map(|board| board.and_then(|_| fitted.next().copied()))
        .collect();
    assemble(&rig, &spread, board_poses, &seen)
}

fn check(
    object_points: &[Vec<Point3<f64>>],
    image_points: &[Vec<Vec<Point2<f64>>>],
    cameras: &[RigCamera],
    outlier_scale: Option<f64>,
) -> Result<()> {
    let invalid =
        |problem: String| Err(Error::InvalidInput(format!("calibrate_cameras: {problem}")));
    if cameras.is_empty() {
        return invalid("no cameras".into());
    }
    if image_points.len() != cameras.len() {
        return invalid(format!(
            "{} cameras need as many lists of image points, got {}",
            cameras.len(),
            image_points.len()
        ));
    }
    if outlier_scale.is_some_and(|scale| !(scale.is_finite() && scale > 0.0)) {
        return invalid("outlier_scale must be positive".into());
    }
    for (i, camera) in cameras.iter().enumerate() {
        if let RigCamera::Known {
            intrinsics, lens, ..
        } = camera
        {
            let finite = match lens {
                Lens::Perspective(lens) => lens.coefficients().iter().all(|c| c.is_finite()),
                Lens::Fisheye(lens) => lens.coefficients().iter().all(|c| c.is_finite()),
            };
            if !finite || require_camera(intrinsics).is_err() {
                return invalid(format!(
                    "camera {i} needs finite parameters, with focal lengths that are not zero"
                ));
            }
        }
    }
    for (view, board) in object_points.iter().enumerate() {
        let flat = |p: &Point3<f64>| p.x.is_finite() && p.y.is_finite() && p.z.abs() <= 1e-9;
        if !board.iter().all(flat) {
            return invalid(format!("board {view} needs finite points with z = 0"));
        }
    }
    for (camera, images) in image_points.iter().enumerate() {
        if images.len() != object_points.len() {
            return invalid(format!(
                "camera {camera} has {} views, but there are {} boards",
                images.len(),
                object_points.len()
            ));
        }
        let views = images.iter().zip(object_points);
        for (view, (image, board)) in views.enumerate() {
            if !image.is_empty() && image.len() != board.len() {
                return invalid(format!(
                    "camera {camera} has {} pixels in view {view} for the {} points of the board",
                    image.len(),
                    board.len()
                ));
            }
        }
    }
    Ok(())
}

/// The points of a board that one camera saw in one view.
struct Seen {
    object: Vec<Point3<f64>>,
    image: Vec<Point2<f64>>,
    /// The points are enough to tell where the board is.
    placeable: bool,
}

impl Seen {
    fn new(board: &[Point3<f64>], image: &[Point2<f64>]) -> Self {
        let seen = board.iter().zip(image);
        let (object, image): (Vec<_>, Vec<_>) = seen
            .filter(|(_, q)| q.x.is_finite() && q.y.is_finite())
            .unzip();
        Self {
            placeable: !nearly_on_one_line(&object),
            object,
            image,
        }
    }

    fn sight(&self, camera: usize) -> Sight<'_> {
        Sight {
            camera,
            object: &self.object,
            image: &self.image,
        }
    }

    /// Root mean square error of a camera with this pose, in pixels.
    fn rms(&self, eye: &AnyEye, pose: &Pose) -> f64 {
        let cost = eye.cost(pose, &self.sight(0), Loss::Squares);
        (cost / self.object.len() as f64).sqrt()
    }

    /// [`rms`](Self::rms), bounded, and at the bound for a board behind the
    /// camera, so that one bad view cannot outvote the others.
    fn misfit(&self, eye: &AnyEye, pose: &Pose) -> f64 {
        const WORST: f64 = 1e3;
        let row = pose.rotation_matrix().row(2).transpose();
        let in_front = |p: &Point3<f64>| row.dot(&p.coords) + pose.translation.z > 0.0;
        if !self.object.iter().all(in_front) {
            return WORST;
        }
        // A NaN counts as the worst, too.
        self.rms(eye, pose).min(WORST)
    }
}

/// Whether all points, or all but one, lie on a line, to a thousandth of its
/// length. Such points with `z = 0` do not determine a homography.
fn nearly_on_one_line(points: &[Point3<f64>]) -> bool {
    if points.len() < 4 {
        return true;
    }
    let n = points.len() as f64;
    let mean = points.iter().map(|p| p.coords.xy()).sum::<Vector2<f64>>() / n;
    let from_mean = || points.iter().map(|p| p.coords.xy() - mean);
    let spread: Matrix2<f64> = from_mean().map(|d| d * d.transpose()).sum();
    // What is left of the spread without one point, and none for the first.
    let without = from_mean().map(|d| spread - d * d.transpose() * (n / (n - 1.0)));
    std::iter::once(spread).chain(without).any(|spread| {
        let middle = 0.5 * spread.trace();
        let half_gap = (0.5 * (spread.m11 - spread.m22)).hypot(spread.m12);
        middle - half_gap <= 1e-6 * (middle + half_gap)
    })
}

/// A camera before it is seen as part of the rig.
struct Alone {
    eye: AnyEye,
    fixed: Fixed,
    /// From the board of every view that the camera can place on its own.
    boards: Vec<Option<Pose>>,
}

fn calibrate_alone(index: usize, camera: &RigCamera, seen: &[Seen]) -> Result<Alone> {
    let placeable = seen.iter().filter(|seen| seen.placeable);
    let views = placeable.clone().count();
    let least = match camera {
        RigCamera::Known { refine: false, .. } => 0,
        RigCamera::Perspective { options, .. }
            if options.initial.is_some() || options.base.initial.is_some() =>
        {
            1
        }
        _ => 3,
    };
    if views < least {
        return Err(Error::InvalidInput(format!(
            "calibrate_cameras: camera {index} needs {least} view{} of at least 4 points of which \
             more than one is off any line, but has {views}; calibrate it before and keep it as \
             it is",
            if least == 1 { "" } else { "s" }
        )));
    }
    let collect = || -> (Vec<_>, Vec<_>) {
        placeable
            .clone()
            .map(|seen| (seen.object.clone(), seen.image.clone()))
            .unzip()
    };
    let failed = |e: Error| Error::AlgorithmError(format!("camera {index}: {e}"));
    match camera {
        RigCamera::Perspective {
            image_size,
            options,
        } => {
            let (object, image) = collect();
            let found = calibrate_camera_extended(&object, &image, *image_size, *options);
            Ok(Alone::new(found.map_err(failed)?, options.fixed(), seen))
        }
        RigCamera::Fisheye {
            image_size,
            options,
        } => {
            let (object, image) = collect();
            let found = calibrate_camera_fisheye(&object, &image, *image_size, *options);
            let fixed = fisheye_fixed_parameters(options);
            Ok(Alone::new(found.map_err(failed)?, fixed, seen))
        }
        RigCamera::Known {
            intrinsics,
            lens,
            refine,
        } => {
            let (fixed, boards) = match lens {
                Lens::Perspective(lens) => (
                    Fixed::known(lens, *refine),
                    place_alone(seen, intrinsics, lens),
                ),
                Lens::Fisheye(lens) => (
                    Fixed::known(lens, *refine),
                    place_alone(seen, intrinsics, lens),
                ),
            };
            Ok(Alone {
                eye: AnyEye::new(*intrinsics, *lens, &fixed),
                fixed,
                boards,
            })
        }
    }
}

/// The boards that a known camera can place.
fn place_alone<L: LensModel>(
    seen: &[Seen],
    intrinsics: &CameraIntrinsics,
    lens: &L,
) -> Vec<Option<Pose>> {
    seen.par_iter()
        .map(|seen| {
            if !seen.placeable {
                return None;
            }
            let object = std::slice::from_ref(&seen.object);
            let image = std::slice::from_ref(&seen.image);
            board_poses(object, image, intrinsics, lens).ok()?.pop()
        })
        .collect()
}

impl Alone {
    fn new<L: LensModel + Into<Lens>>(
        found: CameraCalibrationResult<L>,
        fixed: Fixed,
        seen: &[Seen],
    ) -> Self {
        let mut poses = found.extrinsics.into_iter();
        Self {
            eye: AnyEye::new(found.intrinsics, found.distortion.into(), &fixed),
            fixed,
            boards: seen
                .iter()
                .map(|seen| seen.placeable.then(|| poses.next()).flatten())
                .collect(),
        }
    }
}

/// The pose of every camera relative to the first, along the links with the
/// most common points.
fn chain(alone: &[Alone], seen: &[Vec<Seen>]) -> Result<Vec<Pose>> {
    let count = alone.len();
    let common = |a: usize, b: usize| -> usize {
        let both = alone[a].boards.iter().zip(&alone[b].boards).enumerate();
        both.filter(|(_, (a, b))| a.is_some() && b.is_some())
            .map(|(view, _)| seen[a][view].object.len().min(seen[b][view].object.len()))
            .sum()
    };
    let mut poses: Vec<Option<Pose>> = vec![None; count];
    poses[0] = Some(Pose::identity());
    // The best link of every camera to one that has a pose: points and camera.
    let mut links: Vec<(usize, usize)> = (0..count).map(|b| (common(0, b), 0)).collect();
    loop {
        let open = (0..count).filter(|&b| poses[b].is_none() && links[b].0 > 0);
        // Of equal links the first.
        let Some(next) = open.max_by_key(|&b| (links[b].0, std::cmp::Reverse(b))) else {
            break;
        };
        let from = links[next].1;
        let between = pose_between(&alone[from], &alone[next], &seen[next]);
        poses[next] = poses[from].map(|pose| between.compose(&pose));
        for b in 0..count {
            let points = if poses[b].is_none() {
                common(next, b)
            } else {
                0
            };
            if points > links[b].0 {
                links[b] = (points, next);
            }
        }
    }
    let apart: Vec<usize> = (0..count).filter(|&b| poses[b].is_none()).collect();
    if !apart.is_empty() {
        return Err(Error::InvalidInput(format!(
            "calibrate_cameras: no chain of common views links the cameras {apart:?} to camera 0"
        )));
    }
    Ok(poses.into_iter().flatten().collect())
}

/// The pose from one camera to another that both placed some boards.
///
/// Every common view gives one. A board that is far away or nearly parallel to
/// the image may have been placed wrongly, so the one that fits most views wins.
fn pose_between(from: &Alone, to: &Alone, seen: &[Seen]) -> Pose {
    const MOST: usize = 64;
    let views: Vec<(Pose, Pose, &Seen)> = (from.boards.iter().zip(&to.boards).zip(seen))
        .filter_map(|((from, to), seen)| Some(((*from)?, (*to)?, seen)))
        .collect();
    let step = views.len().div_ceil(MOST).max(1);
    let candidates: Vec<(f64, Pose)> = (views.par_iter().step_by(step))
        .map(|(a, b, _)| {
            let between = b.compose(&a.inverse());
            let misfits = views
                .iter()
                .map(|(board, _, seen)| seen.misfit(&to.eye, &between.compose(board)));
            (misfits.sum(), between)
        })
        .collect();
    let best = candidates.iter().min_by(|a, b| a.0.total_cmp(&b.0));
    best.map_or_else(Pose::identity, |best| best.1)
}

/// The pose from a view's board to the first camera that fits all cameras best,
/// of those that they found alone.
fn place_board(alone: &[Alone], poses: &[Pose], seen: &[Vec<Seen>], view: usize) -> Option<Pose> {
    let candidates = alone
        .iter()
        .zip(poses)
        .filter_map(|(camera, pose)| Some(pose.inverse().compose(&camera.boards[view]?)));
    let misfit = |board: &Pose| -> f64 {
        let cameras = alone.iter().zip(poses).zip(seen);
        cameras
            .filter(|(_, seen)| !seen[view].object.is_empty())
            .map(|((camera, pose), seen)| seen[view].misfit(&camera.eye, &pose.compose(board)))
            .sum()
    };
    let candidates = candidates.map(|board| (misfit(&board), board));
    let best = candidates.min_by(|a, b| a.0.total_cmp(&b.0));
    best.map(|best| best.1)
}

fn assemble(
    rig: &Rig<AnyEye>,
    spread: &[calibration_solver::Spread],
    board_poses: Vec<Option<Pose>>,
    seen: &[Vec<Seen>],
) -> Result<RigCalibration> {
    let mut cameras = Vec::with_capacity(rig.cameras.len());
    let mut view_errors = Vec::with_capacity(rig.cameras.len());
    let (mut all, mut all_points) = (0.0, 0);
    for (((eye, pose), spread), seen) in rig.cameras.iter().zip(&rig.poses).zip(spread).zip(seen) {
        let views = board_poses.iter().zip(seen);
        let errors: Vec<Option<f64>> = views
            .map(|(board, seen)| {
                let board = board.filter(|_| !seen.object.is_empty())?;
                Some(seen.rms(eye, &pose.compose(&board)))
            })
            .collect();
        let used = errors.iter().zip(seen).filter_map(|(error, seen)| {
            let points = seen.object.len();
            error.map(|error| (error * error * points as f64, points))
        });
        let (sum, points) = used.fold((0.0, 0), |sum, view| (sum.0 + view.0, sum.1 + view.1));
        all += sum;
        all_points += points;
        let (intrinsics, lens) = eye.camera();
        let coefficients = match lens {
            Lens::Perspective(lens) => lens.coefficients().len(),
            Lens::Fisheye(lens) => lens.coefficients().len(),
        };
        cameras.push(CalibratedCamera {
            intrinsics,
            lens,
            pose: *pose,
            rms_reprojection_error: (sum / points as f64).sqrt(),
            uncertainty: CameraUncertainty {
                intrinsics: std::array::from_fn(|i| spread.camera[i]),
                lens: spread.camera[4..4 + coefficients].to_vec(),
                pose: spread.pose,
            },
        });
        view_errors.push(errors);
    }
    let rms_reprojection_error = (all / all_points as f64).sqrt();
    if !rms_reprojection_error.is_finite() {
        return Err(Error::AlgorithmError(
            "calibrate_cameras found no cameras that fit the points".into(),
        ));
    }
    Ok(RigCalibration {
        cameras,
        board_poses,
        view_errors,
        rms_reprojection_error,
    })
}
